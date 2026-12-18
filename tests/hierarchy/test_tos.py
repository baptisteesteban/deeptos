"""Tests for tree-of-shapes construction."""

import numpy as np
import pytest

from deeptos.dt import lldt
from deeptos.hierarchy import max_tree, tos
from deeptos.topo import immersion


@pytest.mark.parametrize(
    "image",
    [
        np.array([[10, 0], [0, 10]], dtype=np.uint8),
        np.array([[42]], dtype=np.uint8),
        np.array([[5, 1, 3]], dtype=np.uint8),
    ],
)
def test_matches_immersion_lldt_and_distance_max_tree(image: np.ndarray) -> None:
    """Return the level map and the max-tree of the LLDT distance map."""
    original = image.copy()
    m, M = immersion(image)
    expected_F, D = lldt(m, M, (0, 0))
    expected_parent, expected_R = max_tree(D)

    F, parent, R = tos(image)

    np.testing.assert_array_equal(F, expected_F)
    np.testing.assert_array_equal(parent, expected_parent)
    np.testing.assert_array_equal(R, expected_R)
    np.testing.assert_array_equal(image, original)


def test_rejects_invalid_images() -> None:
    """Propagate the immersion input requirements."""
    with pytest.raises(ValueError):
        tos(np.empty((0, 1), dtype=np.uint8))
    with pytest.raises(TypeError):
        tos(np.zeros((1, 1), dtype=np.int16))
