"""Compute max-tree component areas."""

import numpy as np
from numba import njit


@njit(cache=True)
def _compute_area_core(
    parents: np.ndarray,
    traversal: np.ndarray,
    area: np.ndarray,
) -> np.ndarray:
    """Accumulate pixel contributions toward their tree ancestors.

    Parameters
    ----------
    parents : numpy.ndarray
        Flat parent indices with dtype ``numpy.intp``.
    traversal : numpy.ndarray
        Parent-before-child pixel order with dtype ``numpy.intp``.
    area : numpy.ndarray
        Flat initial contributions with dtype ``numpy.intp``.

    Returns
    -------
    numpy.ndarray
        Flat accumulated areas with dtype ``numpy.intp``.
    """
    for order in range(traversal.size - 1, 0, -1):
        pixel = traversal[order]
        area[parents[pixel]] += area[pixel]
    return area


def compute_area(
    parent: np.ndarray, R: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Compute the pixel count of each canonical max-tree component.

    The tree must be a valid ``(parent, R)`` pair returned by
    :func:`deeptos.hierarchy.max_tree`. Values at noncanonical pixels are
    their accumulated contributions, not necessarily component areas.
    When ``weights`` is given, each pixel counts for its weight instead of 1,
    for example to count only some pixels of the tree.

    Parameters
    ----------
    parent : numpy.ndarray
        Two-dimensional parent indices in C-order flattened coordinates.
    R : numpy.ndarray
        One-dimensional traversal with each parent before its children.
    weights : numpy.ndarray, optional
        Boolean or integer array with the shape of ``parent`` giving the
        contribution of each pixel. Defaults to 1 for every pixel.

    Returns
    -------
    numpy.ndarray
        Area values with the same shape as ``parent`` and dtype ``numpy.intp``.

    Raises
    ------
    TypeError
        If ``parent`` or ``R`` is not an unmasked NumPy array or contains
        unsupported index dtypes, or ``weights`` is not a boolean or integer
        array.
    ValueError
        If ``parent`` is invalid, ``R`` is not a traversal permutation, or
        ``weights`` does not have the shape of ``parent``.
    """
    if not isinstance(parent, np.ndarray) or np.ma.isMaskedArray(parent):
        raise TypeError("parent must be an unmasked NumPy array")
    if not isinstance(R, np.ndarray) or np.ma.isMaskedArray(R):
        raise TypeError("R must be an unmasked NumPy array")
    parent = np.asarray(parent)
    R = np.asarray(R).reshape(-1) if isinstance(R, np.matrix) else np.asarray(R)
    if parent.ndim != 2 or parent.size == 0:
        raise ValueError("parent must be a non-empty two-dimensional array")
    if parent.dtype.kind not in "iu":
        raise TypeError("parent must have an integer dtype")
    if R.ndim != 1 or R.size != parent.size:
        raise ValueError("R must be a one-dimensional traversal permutation")
    if R.dtype.kind not in "iu":
        raise TypeError("R must have an integer dtype")
    parents_raw = parent.ravel(order="C")
    traversal_raw = R
    if (
        np.any(traversal_raw < 0)
        or np.any(traversal_raw >= parent.size)
        or np.unique(traversal_raw).size != parent.size
    ):
        raise ValueError("R must be a permutation of C-order pixel indices")
    if np.any(parents_raw < 0) or np.any(parents_raw >= parent.size):
        raise ValueError("parent indices must refer to pixels in parent")
    parents = parents_raw.astype(np.intp, copy=False)
    traversal = traversal_raw.astype(np.intp, copy=False)
    if weights is None:
        area = np.ones(parent.size, dtype=np.intp)
    else:
        if not isinstance(weights, np.ndarray) or np.ma.isMaskedArray(weights):
            raise TypeError("weights must be an unmasked NumPy array")
        if weights.dtype.kind not in "biu":
            raise TypeError("weights must have a boolean or integer dtype")
        if weights.shape != parent.shape:
            raise ValueError("weights must have the same shape as parent")
        area = weights.ravel(order="C").astype(np.intp)
    area = _compute_area_core(parents, traversal, area)
    return area.reshape(parent.shape)
