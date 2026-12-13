"""Tests for interval-valued image immersion."""

import numpy as np
import pytest

from deeptos.topo import immersion
from deeptos.utils import add_median_border


def test_immerses_pixels_edges_and_cell() -> None:
    """Compute interval endpoints for pixels, edges, and a 0-face."""
    img = np.array([[1, 4], [8, 2]], dtype=np.uint8)

    m, maximum = immersion(img)

    expected_minimum = np.array(
        [[1, 1, 4], [1, 1, 2], [8, 2, 2]],
        dtype=np.uint8,
    )
    expected_maximum = np.array(
        [[1, 4, 4], [8, 8, 4], [8, 8, 2]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(m, expected_minimum)
    np.testing.assert_array_equal(maximum, expected_maximum)
    assert m.dtype == np.uint8
    assert maximum.dtype == np.uint8


@pytest.mark.parametrize(
    "img, expected_minimum, expected_maximum",
    [
        (
            np.array([[3, 1]], dtype=np.uint8),
            np.array([[3, 1, 1]], dtype=np.uint8),
            np.array([[3, 3, 1]], dtype=np.uint8),
        ),
        (
            np.array([[3], [1]], dtype=np.uint8),
            np.array([[3], [1], [1]], dtype=np.uint8),
            np.array([[3], [3], [1]], dtype=np.uint8),
        ),
    ],
)
def test_handles_single_row_or_column(
    img: np.ndarray,
    expected_minimum: np.ndarray,
    expected_maximum: np.ndarray,
) -> None:
    """Produce valid immersions when one dimension has length one."""
    m, maximum = immersion(img)

    np.testing.assert_array_equal(m, expected_minimum)
    np.testing.assert_array_equal(maximum, expected_maximum)


@pytest.mark.parametrize(
    "img",
    [
        np.array([1, 2], dtype=np.uint8),
        np.empty((0, 2), dtype=np.uint8),
    ],
)
def test_rejects_non_2d_or_empty_images(img: np.ndarray) -> None:
    """Reject images without two non-empty dimensions."""
    with pytest.raises(ValueError):
        immersion(img)


def test_rejects_non_uint8_image() -> None:
    """Reject images whose dtype is not uint8."""
    with pytest.raises(TypeError):
        immersion(np.array([[1]], dtype=np.uint16))


def test_immersion_after_border_has_documented_shape() -> None:
    """Preserve the expected shape when adding a border before immersion."""
    img = np.arange(6, dtype=np.uint8).reshape((2, 3))

    m, maximum = immersion(add_median_border(img))

    assert m.shape == (2 * img.shape[0] + 3, 2 * img.shape[1] + 3)
    assert maximum.shape == m.shape


def test_rejects_masked_array() -> None:
    """Reject masked arrays instead of using hidden backing values."""
    img = np.ma.array([[1, 2]], mask=[[False, True]], dtype=np.uint8)
    with pytest.raises(TypeError):
        immersion(img)


def test_accepts_matrix_as_plain_array() -> None:
    """Normalize a NumPy matrix and return ordinary ndarray outputs."""
    img = np.matrix([[1, 2], [3, 4]], dtype=np.uint8)
    m, maximum = immersion(img)
    assert isinstance(m, np.ndarray)
    assert not isinstance(m, np.matrix)
    assert isinstance(maximum, np.ndarray)
