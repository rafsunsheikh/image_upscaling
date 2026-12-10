"""Small helpers around OpenCV's dnn_superres module.

Kept apart from app.py so they can be tested without Streamlit.
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

# Label shown in the app -> (model file, OpenCV model name, scale)
MODELS = {
    "EDSR x4": (HERE / "EDSR_x4.pb", "edsr", 4),
    "LapSRN x8": (HERE / "LapSRN_x8.pb", "lapsrn", 8),
}


def load_model(label):
    """Load one of the bundled models and return a ready OpenCV upscaler."""
    if label not in MODELS:
        raise ValueError(f"unknown model {label!r}, choose one of {sorted(MODELS)}")
    path, name, scale = MODELS[label]
    if int(cv2.__version__.split(".")[0]) >= 5:
        # OpenCV 5 dropped the TensorFlow importer, so these .pb files fail
        # with a confusing ONNX error. Say what is wrong instead.
        raise RuntimeError(
            f"OpenCV {cv2.__version__} cannot read TensorFlow .pb models; "
            "install opencv-contrib-python<5"
        )
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(path))
    sr.setModel(name, scale)
    return sr


def decode_image(data):
    """Turn uploaded file bytes into a BGR image, or raise ValueError."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("the file could not be read as an image")
    return image


def encode_png(image):
    """Encode a BGR image as PNG bytes, ready for a download button."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("the image could not be encoded as PNG")
    return buf.tobytes()
