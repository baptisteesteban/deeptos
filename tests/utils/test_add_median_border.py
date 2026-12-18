"""Tests for median-valued image borders."""

import numpy as np
import pytest

from deeptos.utils import add_median_border


def test_adds_border_using_unique_perimeter_and_upper_median() -> None:
    """Pad the image using the upper median of its unique perimeter."""
    image = np.array(
        [[9, 1, 7], [8, 250, 2], [6, 3, 5]],
        dtype=np.uint8,
    )
    original = image.copy()

    result = add_median_border(image)

    expected = np.array(
        [
            [6, 6, 6, 6, 6],
            [6, 9, 1, 7, 6],
            [6, 8, 250, 2, 6],
            [6, 6, 3, 5, 6],
            [6, 6, 6, 6, 6],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    "image, expected",
    [
        (
            np.array([[9, 1, 7, 3]], dtype=np.uint8),
            np.array(
                [
                    [7, 7, 7, 7, 7, 7],
                    [7, 9, 1, 7, 3, 7],
                    [7, 7, 7, 7, 7, 7],
                ],
                dtype=np.uint8,
            ),
        ),
        (
            np.array([[9], [1], [7], [3]], dtype=np.uint8),
            np.array(
                [
                    [7, 7, 7],
                    [7, 9, 7],
                    [7, 1, 7],
                    [7, 7, 7],
                    [7, 3, 7],
                    [7, 7, 7],
                ],
                dtype=np.uint8,
            ),
        ),
    ],
)
def test_handles_single_row_or_column(
    image: np.ndarray,
    expected: np.ndarray,
) -> None:
    """Treat every pixel as perimeter for a one-row or one-column image."""
    np.testing.assert_array_equal(add_median_border(image), expected)


@pytest.mark.parametrize(
    "image",
    [
        np.array([1, 2], dtype=np.uint8),
        np.empty((0, 2), dtype=np.uint8),
    ],
)
def test_rejects_non_2d_or_empty_images(image: np.ndarray) -> None:
    """Reject images without two non-empty dimensions."""
    with pytest.raises(ValueError):
        add_median_border(image)


def test_rejects_non_uint8_image() -> None:
    """Reject images whose dtype is not uint8."""
    with pytest.raises(TypeError):
        add_median_border(np.array([[1]], dtype=np.uint16))


def test_rejects_masked_array() -> None:
    """Reject masked arrays instead of using hidden backing values."""
    image = np.ma.array([[1, 2]], mask=[[False, True]], dtype=np.uint8)
    with pytest.raises(TypeError):
        add_median_border(image)


def test_accepts_matrix_as_plain_array() -> None:
    """Normalize a NumPy matrix and return an ordinary ndarray."""
    image = np.matrix([[1, 2], [3, 4]], dtype=np.uint8)
    result = add_median_border(image)
    assert isinstance(result, np.ndarray)
    assert not isinstance(result, np.matrix)
