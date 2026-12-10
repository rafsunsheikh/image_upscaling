"""Tests for upscaler.py and a smoke test of the Streamlit app."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import upscaler  # noqa: E402


def small_image():
    # A 20x16 colour gradient: small enough to upscale quickly.
    y, x = np.mgrid[0:16, 0:20]
    return np.dstack([x * 12, y * 15, (x + y) * 6]).astype(np.uint8)


@pytest.mark.parametrize("label,scale", [("EDSR x4", 4), ("LapSRN x8", 8)])
def test_models_upscale_by_their_factor(label, scale):
    sr = upscaler.load_model(label)
    out = sr.upsample(small_image())
    assert out.shape == (16 * scale, 20 * scale, 3)
    assert out.dtype == np.uint8


def test_unknown_model_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown model 'SRGAN x4'"):
        upscaler.load_model("SRGAN x4")


def test_opencv_5_is_refused_with_a_clear_reason(monkeypatch):
    monkeypatch.setattr(upscaler.cv2, "__version__", "5.1.0")
    with pytest.raises(RuntimeError, match=r"cannot read TensorFlow \.pb models"):
        upscaler.load_model("EDSR x4")


def test_png_round_trip_keeps_pixels():
    img = small_image()
    data = upscaler.encode_png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert np.array_equal(upscaler.decode_image(data), img)


def test_non_image_bytes_are_refused_with_reason():
    with pytest.raises(ValueError, match="could not be read as an image"):
        upscaler.decode_image(b"this is not an image")


def test_app_renders_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not at.exception
    assert at.title[0].value == "Image Upscaling with EDSR x4"
    at.selectbox[0].select("LapSRN x8").run()
    assert not at.exception
    assert at.title[0].value == "Image Upscaling with LapSRN x8"
