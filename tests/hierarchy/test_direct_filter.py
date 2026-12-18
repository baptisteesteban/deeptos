"""Tests for direct max-tree attribute filtering."""

from typing import Any

import numpy as np
import pytest

from deeptos.hierarchy import direct_filter, max_tree
from deeptos.hierarchy.attributes import compute_area


def test_area_filter_and_threshold_equality() -> None:
    """Filter plateaus and retain components exactly at the threshold."""
    image = np.array([[3, 2], [2, 1]], dtype=np.uint8)
    parent, R = max_tree(image)
    attributes = compute_area(parent, R)
    copies = image.copy(), parent.copy(), R.copy(), attributes.copy()
    result = direct_filter(image, parent, R, attributes, 3)
    np.testing.assert_array_equal(result, [[2, 2], [2, 1]])
    assert result.dtype == image.dtype
    assert not np.shares_memory(result, image)
    for actual, expected in zip((image, parent, R, attributes), copies, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 4), np.full((2, 2), 1)
    )


def test_nonmonotone_attributes_and_root_fallback() -> None:
    """Keep passing descendants even when ancestors or the root fail."""
    image = np.array([[-2.0, -1.0, 1.0]])
    parent, R = max_tree(image)
    attributes = np.array([[0.5, 0.1, 1.5]])
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 1.0), [[0.0, 0.0, 1.0]]
    )
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 0.5), [[-2.0, -2.0, 1.0]]
    )


def test_noncanonical_attribute_is_not_used() -> None:
    """Reconstruct a flat zone from its canonical representative."""
    image = np.array([[0, 2, 2, 3]])
    parent, R = max_tree(image)
    attributes = np.array([[10, 1, 100, 4]])
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 2), [[0, 0, 0, 3]]
    )


def test_compiled_path_handles_float_image_and_failing_root() -> None:
    """Keep a passing descendant when the compiled path rejects the root."""
    image = np.array([[-2.0, -1.0, 1.0]])
    parent, R = max_tree(image)
    attributes = np.array([[0, 0, 2]], dtype=np.intp)
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 2), [[0.0, 0.0, 1.0]]
    )


def test_large_integer_threshold() -> None:
    """Compare large integers without overflow or floating-point rounding."""
    image = np.array([[1, 2]], dtype=np.uint8)
    parent, R = max_tree(image)
    attributes = np.array([[2**64 - 1, 2**64 - 2]], dtype=np.uint64)
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 2**64 - 1), [[1, 1]]
    )
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 2**64), [[0, 0]]
    )


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble has no extended precision",
)
def test_extended_float_and_integer_comparisons() -> None:
    """Compare extended floats and adjacent large integers without rounding."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    large_float = np.longdouble(2) ** 64
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, np.array([[large_float]]), 2**64 + 1), [[0]]
    )
    np.testing.assert_array_equal(
        direct_filter(
            image, parent, R, np.array([[2**64 - 1]], dtype=np.uint64), large_float
        ),
        [[0]],
    )


def test_noncontiguous_inputs() -> None:
    """Interpret noncontiguous image and attribute arrays in C order."""
    image = np.array([[9, 3, 9, 2], [9, 2, 9, 1]])[:, 1::2]
    parent, R = max_tree(image)
    attributes = np.full((2, 4), 3.0)[:, 1::2]
    attributes[0, 0] = 1.0
    np.testing.assert_array_equal(
        direct_filter(image, parent, R, attributes, 2.0), [[2, 2], [2, 1]]
    )


@pytest.mark.parametrize(
    "attributes",
    [
        [[1]],
        np.ma.array([[1]], mask=[[False]]),
        np.array([[True]]),
        np.array([[1 + 1j]]),
    ],
)
def test_rejects_unsupported_attributes(attributes: Any) -> None:
    """Reject attributes outside the real NumPy array contract."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    with pytest.raises(TypeError):
        direct_filter(image, parent, R, attributes, 1)


@pytest.mark.parametrize("attributes", [np.array([[np.nan]]), np.ones((1, 2))])
def test_rejects_invalid_attribute_values_or_shape(attributes: np.ndarray) -> None:
    """Reject non-finite attributes and mismatched shapes."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    with pytest.raises(ValueError):
        direct_filter(image, parent, R, attributes, 1)


@pytest.mark.parametrize("threshold", [True, "1", np.array(1), 1j])
def test_rejects_unsupported_threshold(threshold: Any) -> None:
    """Require a real numeric scalar rather than an array or other object."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    with pytest.raises(TypeError):
        direct_filter(image, parent, R, np.array([[1]]), threshold)


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_threshold(threshold: float) -> None:
    """Reject non-finite filtering thresholds."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    with pytest.raises(ValueError):
        direct_filter(image, parent, R, np.array([[1]]), threshold)


def test_accepts_matrix_inputs_as_plain_arrays() -> None:
    """Normalize NumPy matrix image and attribute inputs."""
    image = np.matrix([[1, 2]], dtype=np.uint8)
    parent, R = max_tree(np.asarray(image))
    result = direct_filter(
        image,
        np.asmatrix(parent),
        np.asmatrix(R),
        np.matrix([[2, 1]], dtype=np.uint8),
        2,
    )
    assert isinstance(result, np.ndarray)
    assert not isinstance(result, np.matrix)


@pytest.mark.parametrize(
    "image",
    [
        np.ma.array([[1]], mask=[[True]], dtype=np.uint8),
        np.array([1, 2]),
        np.array([[np.nan]]),
        np.array([[1 + 2j]]),
    ],
)
def test_rejects_invalid_image(image: Any) -> None:
    """Validate the image contract before direct filtering."""
    parent = np.array([[0]], dtype=np.intp)
    R = np.array([0], dtype=np.intp)
    with pytest.raises((TypeError, ValueError)):
        direct_filter(image, parent, R, np.array([[1]]), 1)


def test_rejects_masked_attributes() -> None:
    """Reject masked attributes instead of exposing backing values."""
    image = np.array([[1]])
    parent, R = max_tree(image)
    attributes = np.ma.array([[1]], mask=[[True]])
    with pytest.raises(TypeError):
        direct_filter(image, parent, R, attributes, 1)
