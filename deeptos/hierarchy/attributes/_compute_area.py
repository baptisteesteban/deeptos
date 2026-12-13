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
    """
    parents = parent.ravel(order="C")
    area = np.ones(parent.size, dtype=np.intp)
    for pixel in R[:0:-1]:
        area[parents[pixel]] += area[pixel]
    return area.reshape(parent.shape)
