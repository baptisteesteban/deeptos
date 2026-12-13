"""Construct a canonical max-tree of a grayscale image."""

import numpy as np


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
    traversal : numpy.ndarray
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
    traversal = np.argsort(values, kind="stable").astype(np.intp, copy=False)
    parent = np.empty(image.size, dtype=np.intp)
    union_parent = np.full(image.size, -1, dtype=np.intp)
    offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    if connectivity == 8:
        offsets.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

    def find_root(index: int) -> int:
        """Find a union-find root and compress the traversed path."""
        root = index
        while union_parent[root] != root:
            root = int(union_parent[root])
        while index != root:
            next_index = int(union_parent[index])
            union_parent[index] = root
            index = next_index
        return root

    for pixel in traversal[::-1]:
        parent[pixel] = pixel
        union_parent[pixel] = pixel
        row, column = divmod(int(pixel), width)
        for row_offset, column_offset in offsets:
            neighbor_row = row + row_offset
            neighbor_column = column + column_offset
            if not (0 <= neighbor_row < height and 0 <= neighbor_column < width):
                continue
            neighbor = neighbor_row * width + neighbor_column
            if union_parent[neighbor] == -1:
                continue
            root = find_root(neighbor)
            if root != pixel:
                parent[root] = pixel
                union_parent[root] = pixel

    for pixel in traversal:
        ancestor = parent[pixel]
        if values[parent[ancestor]] == values[ancestor]:
            parent[pixel] = parent[ancestor]

    return parent.reshape(image.shape), traversal
