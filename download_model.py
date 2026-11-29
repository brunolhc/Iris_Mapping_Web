"""Download the MediaPipe Face Landmarker model (run at Docker build time)."""
from facemesh import ensure_model

if __name__ == "__main__":
    print("Model ready at", ensure_model())
