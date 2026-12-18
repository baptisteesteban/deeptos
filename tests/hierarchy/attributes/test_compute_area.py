"""Tests for max-tree component area computation."""

import numpy as np
import pytest

from deeptos.hierarchy import max_tree
from deeptos.hierarchy.attributes import compute_area


@pytest.mark.parametrize("connectivity", [4, 8])
def test_areas_match_upper_level_components(connectivity: int) -> None:
    """Count components independently, including plateaus and diagonal joins."""
    rng = np.random.default_rng(128)
    images = [
        np.array([[7]]),
        np.full((2, 3), 5),
        np.array([[2, 0], [0, 2]]),
        *[rng.integers(-2, 4, size=(3, 4)) for _ in range(25)],
    ]
    for image in images:
        parent, R = max_tree(image, connectivity)
        original_parent, original_R = parent.copy(), R.copy()
        area = compute_area(parent, R)
        values = image.ravel()
        parents = parent.ravel()
        assert area.shape == image.shape
        assert area.dtype == np.dtype(np.intp)
        assert area.ravel()[R[0]] == image.size
        np.testing.assert_array_equal(parent, original_parent)
        np.testing.assert_array_equal(R, original_R)

        for pixel in R:
            if pixel != parents[pixel] and values[pixel] == values[parents[pixel]]:
                continue
            seen = {int(pixel)}
            pending = [int(pixel)]
            while pending:
                row, col = divmod(pending.pop(), image.shape[1])
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if (dr == 0 and dc == 0) or (
                            connectivity == 4 and abs(dr) + abs(dc) != 1
                        ):
                            continue
                        r, c = row + dr, col + dc
                        if 0 <= r < image.shape[0] and 0 <= c < image.shape[1]:
                            neighbor = r * image.shape[1] + c
                            if neighbor not in seen and image[r, c] >= values[pixel]:
                                seen.add(neighbor)
                                pending.append(neighbor)
            assert area.ravel()[pixel] == len(seen)


def test_accepts_matrix_tree_and_returns_plain_array() -> None:
    """Normalize NumPy matrix parent and traversal inputs."""
    parent, R = max_tree(np.array([[1, 2], [3, 4]], dtype=np.uint8))
    area = compute_area(np.asmatrix(parent), np.asmatrix(R))
    assert isinstance(area, np.ndarray)
    assert not isinstance(area, np.matrix)


@pytest.mark.parametrize(
    "parent,R",
    [
        (np.array([0, 1], dtype=np.intp), np.array([0, 1], dtype=np.intp)),
        (np.array([[0]], dtype=np.float64), np.array([0], dtype=np.intp)),
        (np.array([[0]], dtype=np.intp), np.array([[0]], dtype=np.intp)),
        (np.array([[0]], dtype=np.intp), np.array([1], dtype=np.intp)),
        (np.array([[1]], dtype=np.intp), np.array([0], dtype=np.intp)),
        (
            np.ma.array([[0]], mask=[[False]], dtype=np.intp),
            np.array([0], dtype=np.intp),
        ),
    ],
)
def test_rejects_invalid_tree_inputs(parent: np.ndarray, R: np.ndarray) -> None:
    """Reject malformed parent arrays and traversal permutations."""
    with pytest.raises((TypeError, ValueError)):
        compute_area(parent, R)


def test_weights_count_only_selected_pixels() -> None:
    """Accumulate weights instead of ones."""
    parent = np.array([[0, 0, 1]])
    R = np.array([0, 1, 2])
    weights = np.array([[False, True, True]])
    np.testing.assert_array_equal(compute_area(parent, R, weights), [[2, 2, 1]])
    with pytest.raises(ValueError):
        compute_area(parent, R, np.ones((2, 3), dtype=bool))
    with pytest.raises(TypeError):
        compute_area(parent, R, np.ones((1, 3)))
