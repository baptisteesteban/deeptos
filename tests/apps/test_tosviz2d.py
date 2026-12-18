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
from level_lines import level_lines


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
    F = np.zeros((3, 3), np.uint8)
    lines = {1: (np.array([0.0, 1.0, np.nan]), np.array([0.0, 0.0, np.nan]))}
    assert len(make_figure(F).data) == 1
    assert len(make_figure(F, lines).data) == 2
    assert len(make_figure().data) == 0


def test_make_figure_depth_step():
    F = np.zeros((3, 3), np.uint8)
    line = (np.array([0.0, 1.0, np.nan]), np.array([0.0, 0.0, np.nan]))
    lines = {d: line for d in range(1, 8)}
    assert len(make_figure(F, lines, 3).data) == 1 + 3  # depths 1, 4, 7


def _points(x, y):
    return set(zip(x[~np.isnan(x)].tolist(), y[~np.isnan(y)].tolist()))


def test_level_lines_on_0_and_1_faces():
    img = np.zeros((7, 7), np.uint8)
    img[2:5, 2:5] = 200
    img[3, 3] = 100
    F, lines = level_lines(img)
    assert F.shape == (13, 13)
    assert sorted(lines) == [1, 2]
    ring = _points(*lines[2])
    assert ring == {
        (2.5 + dx, 2.5 + dy) for dx in (0, 0.5, 1) for dy in (0, 0.5, 1)
    } - {(3.0, 3.0)}
    for x, y in _points(*lines[1]):
        assert not (x.is_integer() and y.is_integer())


def test_level_lines_constant_image():
    assert level_lines(np.full((4, 5), 7, np.uint8))[1] == {}
