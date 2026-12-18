"""Compute the level lines distance transform of an interval-valued image."""

from heapq import heappop, heappush

import numpy as np
from numba import njit


@njit(cache=True)
def _lldt_core(
    m: np.ndarray,
    M: np.ndarray,
    root_row: int,
    root_column: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate interval values from a validated singleton root.

    Parameters
    ----------
    m : numpy.ndarray
        Lower interval endpoints with dtype ``uint8``.
    M : numpy.ndarray
        Upper interval endpoints with dtype ``uint8``.
    root_row : int
        Row coordinate of the root.
    root_column : int
        Column coordinate of the root.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The level-line map and distance map.

    Raises
    ------
    OverflowError
        If a finite distance reaches the reserved ``uint32`` infinity
        sentinel.
    """
    height, width = m.shape
    infinity = int(np.iinfo(np.uint32).max)
    F = np.empty(m.shape, dtype=np.uint8)
    D = np.full(m.shape, infinity, dtype=np.uint32)
    F[root_row, root_column] = m[root_row, root_column]
    D[root_row, root_column] = 0

    heap = [(0, root_row, root_column)]
    row_offsets = (-1, 0, 0, 1)
    column_offsets = (0, -1, 1, 0)
    while heap:
        distance, row, column = heappop(heap)
        for offset_index in range(4):
            neighbor_row = row + row_offsets[offset_index]
            neighbor_column = column + column_offsets[offset_index]
            if not (0 <= neighbor_row < height and 0 <= neighbor_column < width):
                continue
            if D[neighbor_row, neighbor_column] != infinity:
                continue

            parent_value = np.int64(F[row, column])
            lower = np.int64(m[neighbor_row, neighbor_column])
            upper = np.int64(M[neighbor_row, neighbor_column])
            neighbor_value = min(max(parent_value, lower), upper)
            delta = abs(parent_value - neighbor_value)
            neighbor_distance = int(distance + delta)
            if neighbor_distance >= infinity:
                raise OverflowError("distance exceeds the supported uint32 range")

            F[neighbor_row, neighbor_column] = neighbor_value
            D[neighbor_row, neighbor_column] = np.uint32(neighbor_distance)
            heappush(
                heap,
                (
                    neighbor_distance,
                    neighbor_row,
                    neighbor_column,
                ),
            )

    return F, D


def lldt(
    m: np.ndarray,
    M: np.ndarray,
    p_oo: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the level lines distance transform.

    Parameters
    ----------
    m : numpy.ndarray
        Two-dimensional ``uint8`` array of lower interval endpoints.
    M : numpy.ndarray
        Same-shaped ``uint8`` array of upper interval endpoints.
    p_oo : tuple[int, int]
        Perimeter coordinate with a singleton interval used to start
        propagation.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The level-line map ``F`` (``uint8``) and distance map ``D``
        (``uint32``), both with the same shape as the inputs.

    Raises
    ------
    TypeError
        If either endpoint array is not a ``numpy.ndarray`` with dtype
        ``uint8``.
    ValueError
        If the arrays are empty, not two-dimensional, differently shaped,
        contain an invalid interval, or if ``p_oo`` is invalid.
    OverflowError
        If a finite distance would reach the reserved ``uint32`` infinity
        sentinel.
    """
    if not isinstance(m, np.ndarray) or not isinstance(M, np.ndarray):
        raise TypeError("m and M must be numpy.ndarray instances")
    if np.ma.isMaskedArray(m) or np.ma.isMaskedArray(M):
        raise TypeError("m and M must be unmasked NumPy arrays")
    m = np.asarray(m)
    M = np.asarray(M)
    if m.dtype != np.uint8 or M.dtype != np.uint8:
        raise TypeError("m and M must have dtype uint8")
    if m.ndim != 2 or M.ndim != 2:
        raise ValueError("m and M must be two-dimensional")
    if m.size == 0 or M.size == 0:
        raise ValueError("m and M must be non-empty")
    if m.shape != M.shape:
        raise ValueError("m and M must have the same shape")
    if np.any(m > M):
        raise ValueError("every lower interval endpoint must be <= its upper endpoint")
    if (
        not isinstance(p_oo, tuple)
        or len(p_oo) != 2
        or any(
            not isinstance(coordinate, (int, np.integer))
            or isinstance(coordinate, (bool, np.bool_))
            for coordinate in p_oo
        )
    ):
        raise ValueError("p_oo must be a (row, column) integer coordinate")

    root_row, root_column = (int(coordinate) for coordinate in p_oo)
    height, width = m.shape
    if not (0 <= root_row < height and 0 <= root_column < width):
        raise ValueError("p_oo must be within the input arrays")
    if not (
        root_row == 0
        or root_row == height - 1
        or root_column == 0
        or root_column == width - 1
    ):
        raise ValueError("p_oo must lie on the perimeter")
    if m[root_row, root_column] != M[root_row, root_column]:
        raise ValueError("the interval at p_oo must be a singleton")

    return _lldt_core(m, M, root_row, root_column)
