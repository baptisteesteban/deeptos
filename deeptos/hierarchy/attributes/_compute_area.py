"""Compute max-tree component areas."""

import numpy as np


def compute_area(parent: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Compute the pixel count of each canonical max-tree component.

    The tree must be a valid ``(parent, R)`` pair returned by
    :func:`deeptos.hierarchy.max_tree`. Values at noncanonical pixels are
    their accumulated contributions, not necessarily component areas.

    Parameters
    ----------
    parent : numpy.ndarray
        Two-dimensional parent indices in C-order flattened coordinates.
    R : numpy.ndarray
        One-dimensional traversal with each parent before its children.

    Returns
    -------
    numpy.ndarray
        Area values with the same shape as ``parent`` and dtype ``numpy.intp``.

    Raises
    ------
    TypeError
        If ``parent`` or ``R`` is not an unmasked NumPy array or contains
        unsupported index dtypes.
    ValueError
        If ``parent`` is invalid or ``R`` is not a traversal permutation.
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
    area = np.ones(parent.size, dtype=np.intp)
    for pixel in traversal[:0:-1]:
        area[parents[pixel]] += area[pixel]
    return area.reshape(parent.shape)
