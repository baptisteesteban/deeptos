"""Construct a tree of shapes from a grayscale image."""

import numpy as np

from deeptos.dt import lldt
from deeptos.topo import immersion

from ._max_tree import max_tree


def tos(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a tree of shapes using the level lines distance transform.

    The image is immersed without adding a border. Propagation starts at
    the top-left immersed pixel, and the tree is the 4-connected max-tree
    of the resulting distance map.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty two-dimensional image with dtype ``uint8``.

    Returns
    -------
    F : numpy.ndarray
        Level-line map on the immersed grid, with dtype ``uint8``.
    parent : numpy.ndarray
        Parent indices of the distance map's max-tree, shaped like ``F``.
        Indices refer to the C-order flattened immersed grid.
    R : numpy.ndarray
        One-dimensional C-order pixel indices, with each parent before its
        children.

    Raises
    ------
    TypeError
        If the image does not have dtype ``uint8``.
    ValueError
        If the image is not two-dimensional or has an empty dimension.
    OverflowError
        If a distance reaches the reserved ``uint32`` infinity sentinel.
    """
    m, M = immersion(image)
    F, D = lldt(m, M, (0, 0))
    parent, R = max_tree(D)
    return F, parent, R
