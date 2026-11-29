FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Native libraries MediaPipe loads at runtime (EGL / OpenGL ES). OpenCV is not
# used, so libgl1 and libglib2.0-0 are not needed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# MediaPipe is installed without its dependencies on purpose: it declares
# OpenCV, matplotlib and sounddevice, but the code path this app uses only needs
# NumPy (see _stub_unused_modules in facemesh.py). The version is pinned to the one
# this was tested with. That keeps the installed packages at roughly 130 MB instead of 500+ MB.
COPY requirements-slim.txt .
RUN pip install --no-deps "mediapipe==0.10.33" \
 && pip install -r requirements-slim.txt \
 && find /usr/local/lib/python3.12/site-packages/mediapipe /usr/local/lib/python3.12/site-packages/numpy \
      -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +

COPY . .

# Bake the (~4 MB) MediaPipe Face Landmarker model into the image so the
# container does not need to download anything when it starts.
RUN python download_model.py

# Run as an unprivileged user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Render injects PORT (10000 by default); other hosts can override it too.
ENV PORT=10000
EXPOSE 10000

# One worker (the free tier has 512 MB of RAM) with a few threads.
# --timeout gives the first request room to breathe on a slow, shared CPU.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120 wsgi:app"]
