"""Tests for the level lines distance transform."""

import numpy as np
import pytest

from deeptos.dt import lldt
from deeptos.topo import immersion
from deeptos.utils import add_median_border


def test_computes_distance_and_level_map_from_padded_immersion() -> None:
    """Propagate over a real immersion and preserve interval constraints."""
    img = np.array([[20, 0], [0, 0]], dtype=np.uint8)
    m, maximum = immersion(add_median_border(img))

    F, D = lldt(m, maximum, (0, 0))

    assert F.shape == m.shape
    assert D.shape == m.shape
    assert F.dtype == np.uint8
    assert D.dtype == np.uint32
    assert D[0, 0] == 0
    assert D[2, 2] == 20
    assert np.all(m <= F)
    assert np.all(F <= maximum)

    perimeter = np.zeros(m.shape, dtype=bool)
    perimeter[0, :] = True
    perimeter[-1, :] = True
    perimeter[:, 0] = True
    perimeter[:, -1] = True
    assert np.all(D[perimeter] == 0)


def test_zero_cost_intervals_propagate_the_current_level() -> None:
    """Use zero-cost transitions when the current value lies in an interval."""
    m = np.zeros((5, 5), dtype=np.uint8)
    maximum = np.zeros_like(m)
    m[2, 2] = 10
    maximum[2, 2] = 20

    F, D = lldt(m, maximum, (0, 0))

    assert F[2, 2] == 10
    assert D[2, 2] == 10
    expected_distance = np.zeros((5, 5), dtype=np.uint32)
    expected_distance[2, 2] = 10
    np.testing.assert_array_equal(D, expected_distance)


def test_equal_distance_ties_are_deterministic() -> None:
    """Return identical maps when heap entries have equal distances."""
    m = np.zeros((5, 5), dtype=np.uint8)
    maximum = np.zeros_like(m)
    m[2, 2] = 10
    maximum[2, 2] = 20

    first = lldt(m, maximum, (0, 0))
    second = lldt(m, maximum, (0, 0))

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_rejects_invalid_shapes_and_intervals() -> None:
    """Reject endpoint arrays that violate the input contract."""
    valid = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError):
        lldt(np.zeros((0, 5), dtype=np.uint8), np.zeros((0, 5), dtype=np.uint8), (0, 0))
    with pytest.raises(ValueError):
        lldt(valid, np.zeros((3, 5), dtype=np.uint8), (0, 0))
    with pytest.raises(ValueError):
        lldt(np.zeros((5, 5), dtype=np.uint8), np.ones((5, 5), dtype=np.uint8), (0, 0))
    with pytest.raises(ValueError):
        lldt(np.zeros((5, 5), dtype=np.uint8), valid, (2, 2))
    with pytest.raises(ValueError):
        lldt(valid, valid, (5, 0))


def test_rejects_non_uint8_arrays_and_non_singleton_root() -> None:
    """Reject wrong dtypes and roots with intervals containing multiple values."""
    with pytest.raises(TypeError):
        lldt(
            np.zeros((5, 5), dtype=np.uint16),
            np.zeros((5, 5), dtype=np.uint16),
            (0, 0),
        )

    maximum = np.zeros((5, 5), dtype=np.uint8)
    maximum[0, 0] = 1
    with pytest.raises(ValueError):
        lldt(np.zeros((5, 5), dtype=np.uint8), maximum, (0, 0))


def test_rejects_masked_arrays() -> None:
    """Reject masked endpoint arrays instead of exposing backing values."""
    m = np.ma.array(
        np.zeros((2, 2), dtype=np.uint8), mask=[[False, True], [False, False]]
    )
    maximum = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(TypeError):
        lldt(m, maximum, (0, 0))


def test_accepts_matrix_endpoints() -> None:
    """Normalize NumPy matrix endpoints and return plain ndarrays."""
    m = np.matrix([[0, 0]], dtype=np.uint8)
    maximum = np.matrix([[0, 0]], dtype=np.uint8)
    F, D = lldt(m, maximum, (0, 0))
    assert isinstance(F, np.ndarray)
    assert not isinstance(F, np.matrix)
    assert isinstance(D, np.ndarray)
