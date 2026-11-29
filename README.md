# Iris_mapping

A small web app that finds the human iris in a photo and maps its colours. It can also draw the contour of a face and crop a face and its eyes.

<p align="center">
<img src="https://github.com/user-attachments/assets/43cb7363-dd1a-4c3c-9ee6-dd7179e64fad" height="300" />
</p>

## 1. What this app does

Upload a photo of a face and choose one of four tasks:

| Task | Result |
| --- | --- |
| **Iris Color Mapping** | Finds the iris, classifies the colour of every pixel in its lower half, and reports the percentage of each colour found. |
| **Facial Contour** | Draws the outline of the face over the photo. |
| **Cut Face** | Crops the face and shows where it was found. |
| **Cut Eyes** | Crops both eyes and shows where they were found. |

## 2. How to use it

Use a sharp, well-lit, frontal photo with the whole head in view and both eyes open, so that at least the lower half of each iris is visible (see `static/images/example.jpg`). Choose the image, then click one of the task buttons. The result opens on a new page. Processing usually takes a few seconds; images whose longest side is above 1600 px are downscaled automatically, and uploads are limited to 10 MB.

"Eye 1" and "Eye 2" refer to the left and right eye *as they appear in the image*. The Iris Color Mapping task analyses the eye on the left side of the image.

## 3. Expected results

The figures below show an example of the Iris Color Mapping, Facial Contour, Cut Face and Cut Eyes tasks, in that order.

<p align="center">
<img src="https://github.com/user-attachments/assets/ea78e491-17f3-41c2-b1ac-32d9bdf9b3e5" height="250" />
<img src="https://github.com/user-attachments/assets/c2cde3bb-0977-4e5d-9d68-71761ffefa89" height="250" />
<img src="https://github.com/user-attachments/assets/ca902940-e60c-4a58-971f-55453a76f51a" height="250" />
<img src="https://github.com/user-attachments/assets/a4cd24c6-c84f-4517-8d0b-d4419ad43f70" height="250" />
</p>

Many things influence the Iris Color Mapping result, such as lighting, shadows, reflections, glasses and partially closed eyes. The module aims to give the colour of each pixel in the lower half of the iris and, at the end, computes the percentage of each colour found, which gives interesting results for irises with many colours, as shown below.

<p align="center">
<img src="https://github.com/user-attachments/assets/8bc32135-4731-493d-96a3-fef55ebd12e7" height="450" />
</p>

## 4. How it is done

**Locating the face and irises.** The app uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Face Mesh), which returns 478 landmarks per face, including the centre and four boundary points of each iris (see `facemesh.py`). From those landmarks:

* the **iris** centre and radius come from the iris landmarks. the landmarks describe the iris as a full circle, so its lower half can usually still be located when the eyelid hides part of it;
* the **facial contour** is the face-oval landmark loop;
* the **face crop** is the bounding box of the face oval plus a small margin, and each **eye crop** is the box around the eyelid outline and iris.

**Mapping the colour.** Only the lower half of the iris is used, because the upper half is usually covered by the eyelid in a natural frontal position. The analysed disc is 80% of the iris radius, to stay away from the iris edge and the eyelashes. The pixels are then classified by `iris_color.py`, which offers two criteria. Choose one with the `IRIS_COLOR_METHOD` environment variable (`improved` or `legacy`; default `improved`), or with `EYECOLOR(method=...)`:

* **`improved`** (default). Pixels are converted to CIELAB. Pupil and shadow (very dark pixels) and specular highlights (very bright, nearly colourless pixels) are excluded first. Each remaining pixel is assigned to the nearest of 8 natural iris colours (Dark Brown, Brown, Light Brown, Amber, Hazel, Green, Gray, Blue) using the CIEDE2000 colour difference with a reduced lightness weight, because lighting changes lightness much more than it changes the iris colour. Every reference colour is defined by an RGB value, so the colour shown is exactly the colour that was matched. The result is the share of each colour among the usable pixels (colours below 1% are left out).
* **`legacy`**. The original criterion: 17 hand-picked reference colours, plain Euclidean distance in CIELAB (CIE76), no exclusions, and the assigned colours grouped with k-means (6 clusters), ignoring black.

The reference colours and thresholds of the improved method are hand-picked, not calibrated on labelled photos. They are constants at the top of `iris_color.py` and are meant to be tuned. To compare the two methods on your own images, run the app once with each value of `IRIS_COLOR_METHOD`.

**Keeping it small.** The app only needs NumPy, Pillow, Flask and MediaPipe itself. It does not use OpenCV, SciPy or matplotlib: image handling and drawing use Pillow, and the k-means step is a few lines of NumPy. MediaPipe declares OpenCV and matplotlib as dependencies, but only imports them for a drawing helper this app never calls, so the Docker image installs MediaPipe with `--no-deps` and `facemesh.py` substitutes empty stand-ins for those two modules when they are not installed. Installed packages come to roughly 130 MB instead of more than 500 MB.

Earlier versions used a custom MobileNetV2-UNet segmentation network for the localisation step. It was replaced by Face Mesh, which provides iris landmarks directly, needs no TensorFlow, and removes the 57 MB model file from the repository.

## 5. Run it locally

Tested with Python 3.12 (the version the Docker image uses).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

`requirements.txt` installs everything MediaPipe asks for, including OpenCV and matplotlib. For a minimal local install, run `pip install --no-deps mediapipe==0.10.33` followed by `pip install -r requirements-slim.txt` instead (this is what the Dockerfile does).

Open <http://127.0.0.1:5000>. On first start the app downloads the MediaPipe model (`face_landmarker.task`, about 4 MB) into `models/`; this needs an internet connection once. You can also fetch it ahead of time with `python download_model.py`.

With Docker:

```bash
docker build -t iris-mapping .
docker run --rm -p 10000:10000 iris-mapping
```

Then open <http://localhost:10000>.

Optional environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `5000` (`10000` in Docker) | Port to listen on. |
| `IRIS_COLOR_METHOD` | `improved` | Colour criterion: `improved` or `legacy` (see section 4). |
| `MAX_IMAGE_SIDE` | `1600` | Longest image side, in pixels, before downscaling. |
| `MAX_UPLOAD_MB` | `10` | Maximum upload size. |
| `FACE_LANDMARKER_MODEL` | `models/face_landmarker.task` | Path of the model file. |

## 6. Put it online (Render, free)

The repository is ready to deploy on [Render](https://render.com) as a free Docker web service:

1. Push this repository to GitHub.
2. In the Render dashboard choose **New → Blueprint**, select the repository and apply. Render reads `render.yaml` and builds the `Dockerfile`. (Alternatively: **New → Web Service**, runtime **Docker**, compute plan **Free**, health check path `/healthz`.)
3. Wait for the first build to finish; the app is then available at the `https://<service-name>.onrender.com` address shown in the dashboard.

Things to know about the free plan (see Render's [free instance documentation](https://render.com/docs/free)):

* The service **spins down after 15 minutes without traffic**; the next visit takes about a minute to wake it up.
* It has 0.1 CPU and 512 MB of RAM, so the app is slow when several people use it at the same time, and very large images take longer. Keep `MAX_IMAGE_SIDE` at 1600 or lower.
* There are 750 free instance hours per month, and the filesystem is ephemeral. The app does not need persistent storage: uploads are processed in memory and never written to disk.

Any other host that runs Docker containers works too; the container listens on `$PORT`.

## 7. Privacy

Uploaded photos are processed in memory to build the result page and are not stored by the app. Result pages are sent with `Cache-Control: no-store`. If you host the app publicly, tell your users that their photos are sent to your server.

## 8. Limitations

Results may be inaccurate or fail on non-frontal faces, occlusions, strong shadows or reflections, very small faces, or very low-resolution images. Iris colour names are an approximation based on a fixed palette, not a measurement.

## Credits

Face and iris landmarks by [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache License 2.0).
