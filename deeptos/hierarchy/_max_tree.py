"""Construct a canonical max-tree of a grayscale image."""

import numpy as np
from numba import njit


def _max_tree_core(
    values: np.ndarray,
    height: int,
    width: int,
    R: np.ndarray,
    row_offsets: np.ndarray,
    column_offsets: np.ndarray,
) -> np.ndarray:
    """Build the flat max-tree from validated, flattened input arrays.

    Parameters
    ----------
    values : numpy.ndarray
        C-order flattened image values.
    height : int
        Image height.
    width : int
        Image width.
    R : numpy.ndarray
        Stable ascending pixel traversal.
    row_offsets : numpy.ndarray
        Row offsets for the selected pixel connectivity.
    column_offsets : numpy.ndarray
        Column offsets for the selected pixel connectivity.

    Returns
    -------
    numpy.ndarray
        Flat parent array with dtype ``numpy.intp``.
    """
    parent = np.empty(values.size, dtype=np.intp)
    union_parent = np.full(values.size, -1, dtype=np.intp)

    def find_root(index: int) -> int:
        """Find a union-find root and compress the traversed path."""
        root = index
        while union_parent[root] != root:
            root = union_parent[root]
        while index != root:
            next_index = union_parent[index]
            union_parent[index] = root
            index = next_index
        return root

    for order in range(R.size - 1, -1, -1):
        pixel = R[order]
        parent[pixel] = pixel
        union_parent[pixel] = pixel
        row = pixel // width
        column = pixel % width
        for offset_index in range(row_offsets.size):
            neighbor_row = row + row_offsets[offset_index]
            neighbor_column = column + column_offsets[offset_index]
            if not (0 <= neighbor_row < height and 0 <= neighbor_column < width):
                continue
            neighbor = neighbor_row * width + neighbor_column
            if union_parent[neighbor] == -1:
                continue
            root = find_root(neighbor)
            if root != pixel:
                parent[root] = pixel
                union_parent[root] = pixel

    for order in range(R.size):
        pixel = R[order]
        ancestor = parent[pixel]
        if values[parent[ancestor]] == values[ancestor]:
            parent[pixel] = parent[ancestor]

    return parent


_max_tree_core_jit = njit(cache=True)(_max_tree_core)


def max_tree(image: np.ndarray, connectivity: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Build the canonical max-tree of a two-dimensional image.

    The implementation uses the union-find and canonization approach of
    Berger et al., https://doi.org/10.1109/ICIP.2007.4379949. Pixels in the
    same upper-level component at the same intensity share the smallest
    C-order index among them as their canonical representative.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty, unmasked two-dimensional array of finite real integer
        or floating-point values.
    connectivity : int, optional
        Pixel neighborhood: 4 (default) or 8.

    Returns
    -------
    parent : numpy.ndarray
        Array with the same shape as ``image`` and dtype ``numpy.intp``.
        Each value is the C-order flattened index of its parent. The root
        is its own parent.
    R : numpy.ndarray
        One-dimensional ``numpy.intp`` permutation of C-order pixel indices,
        with every parent appearing before its children.

    Raises
    ------
    TypeError
        If ``image`` is not an unmasked NumPy array, its dtype is not a real
        integer or floating-point dtype, or ``connectivity`` is not an integer.
    ValueError
        If ``image`` is not two-dimensional, is empty, contains non-finite
        values, or ``connectivity`` is not 4 or 8.
    """
    if not isinstance(image, np.ndarray) or np.ma.isMaskedArray(image):
        raise TypeError("image must be an unmasked NumPy array")
    image = np.asarray(image)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("image must have two non-empty dimensions")
    if image.dtype.kind not in "iuf":
        raise TypeError("image must have a real integer or floating-point dtype")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    if isinstance(connectivity, (bool, np.bool_)) or not isinstance(
        connectivity, (int, np.integer)
    ):
        raise TypeError("connectivity must be an integer")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    height, width = image.shape
    values = image.ravel(order="C")
    R = np.argsort(values, kind="stable").astype(np.intp, copy=False)
    offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    row_offsets = np.array([offset[0] for offset in offsets], dtype=np.intp)
    column_offsets = np.array([offset[1] for offset in offsets], dtype=np.intp)
    core = (
        _max_tree_core_jit
        if values.dtype.kind in "iu" or values.dtype.itemsize in (4, 8)
        else _max_tree_core
    )
    parent = core(values, height, width, R, row_offsets, column_offsets)
    return parent.reshape(image.shape), R
