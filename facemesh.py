"""Face / iris localisation with MediaPipe Face Landmarker (Face Mesh).

This module replaces the custom MobileNetV2-UNet segmentation network that the
project used before. MediaPipe's Face Landmarker returns 478 landmarks per face:
468 face-mesh points + 10 iris points (a centre and four boundary points for
each iris). From those landmarks we derive:

  * the iris centre and radius of both eyes,
  * the face oval (contour),
  * the eyelid outline of both eyes (used for cropping).

The model file (``face_landmarker.task``, ~4 MB) is downloaded automatically the
first time it is needed, so ``python app.py`` works out of the box. The Dockerfile
downloads it at build time so the container starts without network access.
"""

import importlib.util
import os
import sys
import tempfile
import threading
import types
import urllib.request
from dataclasses import dataclass, field
from typing import List

import numpy as np


def _stub_unused_modules(*packages):
    """Let ``import mediapipe`` work without OpenCV and matplotlib installed.

    MediaPipe imports ``cv2`` and ``matplotlib.pyplot`` at start-up, but only
    inside ``vision/drawing_utils.py`` (helpers to draw landmarks), which this
    project never uses. Skipping those two packages saves ~150 MB. A package is
    only stubbed if it is NOT installed, so nothing changes where it is present.
    """
    class _Dummy:
        def __getattr__(self, name):
            return _Dummy()

        def __call__(self, *args, **kwargs):
            return _Dummy()

    def make_stub(name):
        module = types.ModuleType(name)
        module.__path__ = []   # looks like an (empty) package: submodules must be registered below
        module.__getattr__ = lambda attr: (_ for _ in ()).throw(AttributeError(attr)) \
            if attr.startswith("__") else _Dummy()
        return module

    for package, submodules in packages:
        try:
            installed = importlib.util.find_spec(package) is not None   # top-level name only
        except (ImportError, ValueError):
            installed = False
        if installed:
            continue
        sys.modules[package] = make_stub(package)
        for submodule in submodules:
            sys.modules[f"{package}.{submodule}"] = make_stub(f"{package}.{submodule}")


_stub_unused_modules(("cv2", ()), ("matplotlib", ("pyplot",)))

import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.environ.get(
    "FACE_LANDMARKER_MODEL",
    os.path.join(BASE_DIR, "models", "face_landmarker.task"))

# --- Landmark indices (MediaPipe Face Mesh topology, 478 points) -------------
# Face oval, in drawing order (36 points).
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Eyelid outlines.
RIGHT_EYE_OUTLINE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158,
                     159, 160, 161, 246]
LEFT_EYE_OUTLINE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388,
                    387, 386, 385, 384, 398]

# Iris: (centre, four boundary points).
RIGHT_IRIS = (468, [469, 470, 471, 472])
LEFT_IRIS = (473, [474, 475, 476, 477])


class FaceNotFound(Exception):
    """Raised when no face (or no iris landmarks) could be located."""


@dataclass
class EyeGeometry:
    center: tuple          # (x, y) in pixels
    radius: float          # iris radius in pixels
    outline: np.ndarray    # (N, 2) eyelid outline in pixels


@dataclass
class FaceGeometry:
    oval: np.ndarray                                  # (36, 2) pixels
    eyes: List[EyeGeometry] = field(default_factory=list)  # sorted left -> right in the image


def ensure_model(path: str = MODEL_PATH) -> str:
    """Download the Face Landmarker model if it is not on disk yet."""
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading Face Landmarker model to {path} ...", flush=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
    os.close(fd)
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)  # atomic: never leaves a half-written model
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


class FaceMeshDetector:
    """Thin, thread-safe wrapper around ``vision.FaceLandmarker``."""

    def __init__(self, model_path: str = MODEL_PATH):
        ensure_model(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._lock = threading.Lock()  # the landmarker is not safe for concurrent calls

    def detect(self, rgb_image: np.ndarray) -> FaceGeometry:
        """Locate the face and irises in an RGB uint8 image."""
        height, width = rgb_image.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb_image))
        with self._lock:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            raise FaceNotFound("No face was found in the image.")
        landmarks = result.face_landmarks[0]
        if len(landmarks) < 478:
            raise FaceNotFound("The iris landmarks were not found in the image.")
        return landmarks_to_geometry(landmarks, width, height)

    def close(self):
        self._landmarker.close()


def landmarks_to_geometry(landmarks, width: int, height: int) -> FaceGeometry:
    """Convert normalised MediaPipe landmarks to pixel-space geometry."""
    pts = np.array([(lm.x * width, lm.y * height) for lm in landmarks],
                   dtype=np.float64)

    def eye(iris, outline_idx):
        centre_idx, ring_idx = iris
        centre = pts[centre_idx]
        radius = float(np.mean(np.linalg.norm(pts[ring_idx] - centre, axis=1)))
        return EyeGeometry(center=(float(centre[0]), float(centre[1])),
                           radius=radius,
                           outline=pts[outline_idx])

    eyes = [eye(RIGHT_IRIS, RIGHT_EYE_OUTLINE), eye(LEFT_IRIS, LEFT_EYE_OUTLINE)]
    # Order by position in the image (left -> right) so "Eye 1" is always the
    # eye on the left side of the picture, whatever the subject's orientation.
    eyes.sort(key=lambda e: e.center[0])
    return FaceGeometry(oval=pts[FACE_OVAL], eyes=eyes)
