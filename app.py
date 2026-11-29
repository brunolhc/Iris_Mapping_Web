"""Iris Mapping - Flask app.

Locates the face and irises with MediaPipe Face Mesh (see ``facemesh.py``) and
offers four tasks: iris colour mapping, facial contour, face cut and eye cut.

Uploaded images are processed in memory only: nothing is written to disk.
"""

import base64
import logging
import os
from io import BytesIO

import numpy as np
from flask import Flask, redirect, render_template, request, url_for
from PIL import Image, ImageDraw, ImageFont, ImageOps
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import iris_color
from facemesh import FaceMeshDetector, FaceNotFound

# Images larger than this (longest side, in pixels) are downscaled before processing.
MAX_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", 1600))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 10))
MAX_PIXELS = 50_000_000  # refuse absurdly large images before decoding them

###############################################################################
class EYECOLOR():
###############################################################################
  def __init__(self, detector=None, method=None):
    self.detector = detector or FaceMeshDetector()
    # "improved" (default) or "legacy"; see iris_color.py. Can also be set with
    # the IRIS_COLOR_METHOD environment variable.
    self.method = iris_color.check_method(method) if method else iris_color.default_method()

  def __call__(self, inp_image):
    return self.eye_position_n_color(inp_image, is_bgr=False)

################################################################################
  def iris_refination(self, image):
################################################################################
    """Centre and radius of each iris, ordered left -> right in the image."""
    geometry = self.detector.detect(image)
    center_e = [e.center for e in geometry.eyes]
    radius_e = [e.radius for e in geometry.eyes]
    return center_e, radius_e

################################################################################
  def eye_position_n_color(self, inp_image, is_bgr, full_eye=False):
################################################################################
    image_height, image_width, channels = inp_image.shape

    center_e, radius_e = self.iris_refination(inp_image)
    # Use 80% of the iris radius to stay away from the limbus and eyelashes.
    radius = 0.8 * radius_e[0]
    cx, cy = center_e[0]
    if is_bgr:
      inp_image = np.ascontiguousarray(inp_image[..., ::-1])  # BGR -> RGB
    inp_image = inp_image.copy()

    # Crop: by default only the lower half of the iris (the upper half is
    # usually covered by the eyelid).
    x0 = max(0, int(cx - radius))
    x1 = min(image_width, int(cx + radius))
    y0 = max(0, int(cy - full_eye * radius))
    y1 = min(image_height, int(cy + radius))
    if x1 <= x0 or y1 <= y0:
      raise FaceNotFound("The iris is outside the image.")

    eye_orig = inp_image[y0:y1, x0:x1, :].copy()

    xx = np.arange(x0, x1)[None, :]
    yy = np.arange(y0, y1)[:, None]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2

    try:
      analysis = iris_color.analyse(eye_orig, inside, self.method)
    except iris_color.IrisColorError as error:
      raise FaceNotFound(str(error))
    eye_rgb = analysis.map_rgb
    frequency_percent = [(name, rgb, "{:.2f}".format(fraction))
                         for name, rgb, fraction in analysis.shares]

    pixel_x = int(cx - 0.6*radius)
    pixel_y = int(cy)

    border_h = [int(0.02*image_height), int(0.02*image_height)]
    border_w = [int(0.005*image_width), int(0.01*image_width)]

    top_name, top_rgb, _ = analysis.shares[0]
    rgb_color = np.array(top_rgb)
    word = top_name.split(' ')[-1]   # "Light Brown" -> "Brown"

    pil_image = Image.fromarray(inp_image)
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default(size=max(14, round(0.03*image_width)))
    left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
    text_w, text_h = right - left, bottom - top

    line_end_y = pixel_y + int(0.1*image_height)
    draw.line([(pixel_x, pixel_y), (pixel_x, line_end_y)], fill=(0, 0, 0), width=1)

    box_x0 = pixel_x + 4 - border_w[0]
    box_y0 = line_end_y - text_h - border_h[0]
    draw.rectangle([box_x0, box_y0,
                    box_x0 + border_w[0] + text_w + border_w[1],
                    box_y0 + border_h[0] + text_h + border_h[1]],
                   fill=tuple(int(c) for c in rgb_color))
    draw.text((pixel_x + 4 - left, box_y0 + border_h[0] - top), word,
              font=font, fill=(255, 255, 255))
    inp_image = np.asarray(pil_image)

    result = []
    for l in frequency_percent:
      result.append(str(int(100*float(l[2]))) + '%' + ' ' + l[0])

    return inp_image, eye_rgb, eye_orig, frequency_percent, result

################################################################################
  def facial_contour(self, inp_image):
################################################################################
    image_height, image_width, _ = inp_image.shape
    geometry = self.detector.detect(inp_image)

    pil_image = Image.fromarray(inp_image)
    points = [tuple(p) for p in np.round(geometry.oval).astype(int).tolist()]
    ImageDraw.Draw(pil_image).line(points + points[:1], fill=(0, 255, 0),
                                   width=max(2, int(image_width/300)), joint="curve")
    image_contours = np.asarray(pil_image)
    return image_contours

################################################################################
  def face_bbox(self, geometry, image_width, image_height):
################################################################################
    """Pixel box (x0, y0, x1, y1) around the face oval, with a small margin."""
    (x0, y0), (x1, y1) = geometry.oval.min(axis=0), geometry.oval.max(axis=0)
    pad_x, pad_y = 0.04*(x1 - x0), 0.04*(y1 - y0)
    return _clamp_box(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y,
                      image_width, image_height)

################################################################################
  def eye_bbox(self, geometry, image_width, image_height):
################################################################################
    """Pixel boxes around each eye (eyelids + iris), left -> right in the image."""
    boxes = []
    for eye in geometry.eyes:
      (x0, y0), (x1, y1) = eye.outline.min(axis=0), eye.outline.max(axis=0)
      y0 = min(y0, eye.center[1] - eye.radius)
      y1 = max(y1, eye.center[1] + eye.radius)
      pad_x, pad_y = 0.30*(x1 - x0), 0.80*(y1 - y0)
      boxes.append(_clamp_box(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y,
                              image_width, image_height))
    return boxes

################################################################################
  def cut_face_n_eyes(self, inp_image):
################################################################################
    image_height, image_width, _ = inp_image.shape
    geometry = self.detector.detect(inp_image)

    fx0, fy0, fx1, fy1 = self.face_bbox(geometry, image_width, image_height)
    (e1x0, e1y0, e1x1, e1y1), (e2x0, e2y0, e2x1, e2y1) = \
        self.eye_bbox(geometry, image_width, image_height)

    face = inp_image[fy0:fy1, fx0:fx1, :].copy()
    eye1 = inp_image[e1y0:e1y1, e1x0:e1x1, :].copy()
    eye2 = inp_image[e2y0:e2y1, e2x0:e2x1, :].copy()

    thickness = max(2, int(image_width/400))
    pil_image = Image.fromarray(inp_image)
    draw = ImageDraw.Draw(pil_image)
    for box in [(fx0, fy0, fx1, fy1),
                (e1x0, e1y0, e1x1, e1y1),
                (e2x0, e2y0, e2x1, e2y1)]:
      draw.rectangle(box, outline=(0, 0, 255), width=thickness)
    image_bbox = np.asarray(pil_image)

    return image_bbox, face, eye1, eye2
#########################################################################################################


def _clamp_box(x0, y0, x1, y1, width, height):
  """Round a float box to ints inside the image; guarantees a non-empty area."""
  x0, x1 = int(max(0, np.floor(x0))), int(min(width, np.ceil(x1)))
  y0, y1 = int(max(0, np.floor(y0))), int(min(height, np.ceil(y1)))
  if x1 <= x0 or y1 <= y0:
    raise FaceNotFound("The face is outside the image.")
  return x0, y0, x1, y1


###############################################################################
# Image helpers (everything stays in memory)
###############################################################################
class UserError(Exception):
  """A problem with the upload that the user can fix."""


def read_upload(file_storage):
  """Decode an uploaded image to an RGB array, downscaling very large images."""
  try:
    image = Image.open(BytesIO(file_storage.read()))
    if image.width * image.height > MAX_PIXELS:
      raise UserError("That image has too many pixels. Please upload a smaller one.")
    image.draft("RGB", (MAX_SIDE, MAX_SIDE))   # JPEG: decode directly at reduced size
    image = ImageOps.exif_transpose(image).convert("RGB")
  except UserError:
    raise
  except Exception:
    raise UserError("That file could not be read as an image. Please upload a JPG or PNG.")
  image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
  return np.array(image)


def to_data_uri(rgb, quality=92):
  """RGB array -> base64 JPEG data URI, ready for an <img src>."""
  buffer = BytesIO()
  Image.fromarray(np.asarray(rgb, np.uint8)).save(buffer, "JPEG", quality=quality)
  return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode('ascii')


###############################################################################
# Flask app
###############################################################################
app = Flask(__name__, template_folder='./template', static_folder='./static')
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024
logging.basicConfig(level=logging.INFO)

eye_color = None


def init_models():
  """Load the Face Mesh model once (called at start-up by wsgi.py / __main__)."""
  global eye_color
  if eye_color is None:
    eye_color = EYECOLOR()
  return eye_color


@app.after_request
def no_store(response):
  # Results contain the user's photo: don't let browsers/proxies cache them.
  if request.method == 'POST':
    response.headers['Cache-Control'] = 'no-store'
  return response


@app.route('/')
def index():
  return render_template('index.html')


@app.route('/healthz')
def healthz():
  return 'ok'


@app.route('/requests', methods=['POST', 'GET'])
def tasks():
  if request.method == 'GET':
    return redirect(url_for('index'))

  uploaded_image = request.files.get('image')
  if uploaded_image is None or uploaded_image.filename == '':
    raise UserError("No image was uploaded.")
  rgb_image = read_upload(uploaded_image)
  detector = init_models()

  if request.form.get('iris_map') == 'Iris Color Mapping':
    annotated, eye_map, eye_orig, _, result = detector(rgb_image)
    return render_template('eye_map_res.html',
                           result=result,
                           iris_img=to_data_uri(eye_orig),
                           map_img=to_data_uri(eye_map),
                           annotated_img=to_data_uri(annotated))

  elif request.form.get('facial_contours') == 'Facial Contour':
    annotated = detector.facial_contour(rgb_image)
    return render_template('facial_contour_res.html',
                           annotated_img=to_data_uri(annotated))

  elif request.form.get('cut_face') == 'Cut Face':
    annotated, face, _, _ = detector.cut_face_n_eyes(rgb_image)
    return render_template('face_cut_res.html',
                           annotated_img=to_data_uri(annotated),
                           face_img=to_data_uri(face))

  elif request.form.get('cut_eyes') == 'Cut Eyes':
    annotated, _, eye1, eye2 = detector.cut_face_n_eyes(rgb_image)
    return render_template('eye_cut_res.html',
                           annotated_img=to_data_uri(annotated),
                           eye1_img=to_data_uri(eye1),
                           eye2_img=to_data_uri(eye2))

  raise UserError("Unknown task. Please choose one of the buttons.")


@app.errorhandler(UserError)
def handle_user_error(error):
  return render_template('error.html', message=str(error)), 400


@app.errorhandler(FaceNotFound)
def handle_face_not_found(error):
  return render_template(
      'error.html',
      message=f"{error} Try a sharper, well-lit, frontal photo with the whole face and both eyes visible."), 422


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(error):
  return render_template('error.html',
                         message=f"The image is too large (limit: {MAX_UPLOAD_MB} MB)."), 413


@app.errorhandler(Exception)
def handle_unexpected(error):
  if isinstance(error, HTTPException):
    return error
  app.logger.exception("Unexpected error")
  return render_template('error.html',
                         message="Something went wrong while processing the image."), 500


if __name__ == '__main__':
  init_models()
  app.run(host='127.0.0.1', port=int(os.environ.get("PORT", 5000)), debug=False)
