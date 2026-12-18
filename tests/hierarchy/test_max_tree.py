"""Tests for canonical max-tree construction."""

from typing import Any

import numpy as np
import pytest

from deeptos.hierarchy import max_tree


def _components(mask: np.ndarray, connectivity: int) -> list[set[int]]:
    """Find connected components independently of the max-tree implementation."""
    height, width = mask.shape
    unvisited = set(np.flatnonzero(mask))
    components = []
    while unvisited:
        start = unvisited.pop()
        component = {int(start)}
        pending = [int(start)]
        while pending:
            row, column = divmod(pending.pop(), width)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr == 0 and dc == 0) or (
                        connectivity == 4 and abs(dr) + abs(dc) != 1
                    ):
                        continue
                    r, c = row + dr, column + dc
                    neighbor = r * width + c
                    if 0 <= r < height and 0 <= c < width and neighbor in unvisited:
                        unvisited.remove(neighbor)
                        component.add(neighbor)
                        pending.append(neighbor)
        components.append(component)
    return components


def _assert_tree(image: np.ndarray, connectivity: int) -> None:
    """Check all upper-level components and canonical representatives."""
    original = image.copy()
    parent, R = max_tree(image, connectivity)
    values = image.ravel(order="C")
    parents = parent.ravel()
    assert parent.shape == image.shape
    assert parent.dtype == np.dtype(np.intp)
    assert R.dtype == np.dtype(np.intp)
    np.testing.assert_array_equal(np.sort(R), np.arange(image.size))
    np.testing.assert_array_equal(image, original)
    assert np.all((0 <= parents) & (parents < image.size))
    assert np.all(values[parents] <= values)
    roots = np.flatnonzero(parents == np.arange(image.size))
    assert len(roots) == 1
    position = np.empty(image.size, dtype=np.intp)
    position[R] = np.arange(image.size)
    for pixel in R:
        if parents[pixel] != pixel:
            assert position[parents[pixel]] < position[pixel]
        ancestor = parents[pixel]
        assert (
            parents[ancestor] == ancestor
            or values[parents[ancestor]] < values[ancestor]
        )

    for level in np.unique(values):
        expected = _components(image >= level, connectivity)
        actual: dict[int, set[int]] = {}
        for pixel in np.flatnonzero(values >= level):
            root = int(pixel)
            while parents[root] != root and values[parents[root]] >= level:
                root = int(parents[root])
            actual.setdefault(root, set()).add(int(pixel))
        assert {frozenset(c) for c in expected} == {
            frozenset(c) for c in actual.values()
        }
        for component in expected:
            level_pixels = [pixel for pixel in component if values[pixel] == level]
            if not level_pixels:
                continue
            representative = min(level_pixels)
            for pixel in level_pixels:
                if pixel != representative:
                    assert parents[pixel] == representative
            assert (
                parents[representative] == representative
                or values[parents[representative]] < level
            )


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize(
    "image",
    [
        np.array([[7]]),
        np.full((3, 4), 5, dtype=np.uint8),
        np.array([[2, 1, 2]]),
        np.array([[2, 0], [0, 2]]),
        np.array([[1, 3, 1], [1, 3, 1], [0, 0, 0]]),
        np.array([[0, -1, 2], [4, 0, -2]], dtype=np.int64),
        np.array([[0.5, -2.0], [0.5, 1.25]], dtype=np.float64),
        np.array([[0, 2**64 - 1, 2**63]], dtype=np.uint64),
        np.arange(30, dtype=np.int16).reshape(5, 6)[::-2, ::2],
    ],
)
def test_matches_upper_level_components(image: np.ndarray, connectivity: int) -> None:
    """Represent each threshold component and its canonical level pixels."""
    _assert_tree(image, connectivity)
    first = max_tree(image, connectivity)
    second = max_tree(image, connectivity)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


@pytest.mark.parametrize("connectivity", [4, 8])
def test_random_small_images(connectivity: int) -> None:
    """Match an independent component oracle on small repeated-level images."""
    rng = np.random.default_rng(2027)
    for _ in range(100):
        image = rng.integers(-2, 4, size=(3, 4))
        _assert_tree(image, connectivity)


def test_diagonal_connectivity_changes_peak_components() -> None:
    """Merge diagonal maxima only under 8-connectivity."""
    image = np.array([[2, 0], [0, 2]])
    parent4, _ = max_tree(image, 4)
    parent8, _ = max_tree(image, 8)
    np.testing.assert_array_equal(parent4.ravel(), [1, 1, 1, 1])
    np.testing.assert_array_equal(parent8.ravel(), [1, 1, 1, 0])
    np.testing.assert_array_equal(max_tree(image)[0], parent4)


@pytest.mark.parametrize(
    "image",
    [
        np.array([1, 2]),
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[-np.inf]]),
    ],
)
def test_rejects_invalid_image_values_or_shape(image: np.ndarray) -> None:
    """Reject invalid dimensions, empty images, and non-finite values."""
    with pytest.raises(ValueError):
        max_tree(image)


@pytest.mark.parametrize(
    "image",
    [
        [[1]],
        np.array([[True]]),
        np.array([[1 + 2j]]),
        np.array([["1"]]),
        np.array([[1]], dtype=object),
        np.array([[1]], dtype="timedelta64[D]"),
        np.array([["2020-01-01"]], dtype="datetime64[D]"),
        np.ma.array([[1]], mask=[[True]]),
    ],
)
def test_rejects_unsupported_image_types(image: Any) -> None:
    """Reject non-arrays and non-real-numeric dtypes."""
    with pytest.raises(TypeError):
        max_tree(image)


@pytest.mark.parametrize("connectivity", [0, 1, 6, 9])
def test_rejects_invalid_connectivity(connectivity: int) -> None:
    """Reject unsupported integer neighborhoods."""
    with pytest.raises(ValueError):
        max_tree(np.array([[1]]), connectivity)


@pytest.mark.parametrize("connectivity", [4.0, True, "4"])
def test_rejects_non_integer_connectivity(connectivity: Any) -> None:
    """Reject connectivity values that are not integers."""
    with pytest.raises(TypeError):
        max_tree(np.array([[1]]), connectivity)


def test_accepts_matrix_as_plain_array() -> None:
    """Normalize a NumPy matrix before C-order flattening."""
    image = np.matrix([[1, 2], [3, 4]], dtype=np.uint8)
    parent, R = max_tree(image)
    assert isinstance(parent, np.ndarray)
    assert not isinstance(parent, np.matrix)
    assert isinstance(R, np.ndarray)


@pytest.mark.parametrize("dtype", [np.float16, np.longdouble])
def test_falls_back_for_float_dtypes_outside_numba_support(
    dtype: type[np.floating],
) -> None:
    """Keep accepted floating dtypes working when Numba cannot compile them."""
    image = np.array([[0.5, -2.0], [0.5, 1.25]], dtype=dtype)
    expected = max_tree(image.astype(np.float64))
    actual = max_tree(image)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
