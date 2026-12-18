import base64
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[2] / "apps/tosviz2d/src"))

from components import make_figure
from image_io import decode_upload


def _url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_decode_grayscale():
    arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
    out = decode_upload(_url(Image.fromarray(arr)))
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, arr)


def test_decode_rejects_rgb():
    with pytest.raises(ValueError):
        decode_upload(_url(Image.new("RGB", (2, 2))))


def test_decode_rejects_garbage():
    with pytest.raises(ValueError):
        decode_upload("data:text/plain;base64,aGVsbG8=")


def test_make_figure():
    assert len(make_figure(np.zeros((2, 2), np.uint8)).data) == 1
    assert len(make_figure().data) == 0
