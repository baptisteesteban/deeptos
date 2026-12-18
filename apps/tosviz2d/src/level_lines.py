"""Level lines of the tree of shapes, drawn on the 0- and 1-faces."""

import numpy as np
from numba import njit

from deeptos.dt import lldt
from deeptos.hierarchy import max_tree
from deeptos.topo import immersion
from deeptos.utils import add_median_border

LevelLines = dict[int, tuple[np.ndarray, np.ndarray]]


@njit(cache=True)
def _canonical(parent: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Map each pixel to the canonical element of its max-tree node.

    Parameters
    ----------
    parent : numpy.ndarray
        Flat canonical max-tree parents.
    D : numpy.ndarray
        Flat distance map the tree was built on.

    Returns
    -------
    numpy.ndarray
        Flat canonical element of every pixel.
    """
    node = np.arange(parent.size)
    for p in range(parent.size):
        if D[parent[p]] == D[p]:
            node[p] = parent[p]
    return node


@njit(cache=True)
def _depths(parent: np.ndarray, node: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Compute the depth of every canonical node (the root has depth 0).

    Parameters
    ----------
    parent : numpy.ndarray
        Flat canonical max-tree parents.
    node : numpy.ndarray
        Flat canonical element of every pixel.
    R : numpy.ndarray
        Parent-before-child traversal.

    Returns
    -------
    numpy.ndarray
        Flat depths, only meaningful at canonical elements.
    """
    depth = np.zeros(parent.size, dtype=np.int64)
    for k in range(1, R.size):
        p = R[k]
        if node[p] == p:
            depth[p] = depth[parent[p]] + 1
    return depth


@njit(cache=True)
def _border_faces(
    parent: np.ndarray, node: np.ndarray, D: np.ndarray, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """List the (shape, face) pairs where the face is on the outer border.

    A border face lies outside the shape and is 8-adjacent to it.

    Parameters
    ----------
    parent : numpy.ndarray
        Flat canonical max-tree parents.
    node : numpy.ndarray
        Flat canonical element of every pixel.
    D : numpy.ndarray
        Flat distance map.
    height, width : int
        Shape of the immersed grid.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Shape (canonical element) and flat face index of each border face,
        restricted to 0- and 1-faces.
        Pairs may be repeated.
    """
    shapes = []
    faces = []
    for r in range(height):
        for c in range(width):
            p = r * width + c
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if r + dr >= height or not 0 <= c + dc < width:
                    continue
                q = (r + dr) * width + c + dc
                a, b = node[p], node[q]
                outer = p
                if D[a] > D[b]:
                    a, b = b, a
                    outer = q
                if (outer // width) % 2 == 0 and (outer % width) % 2 == 0:
                    continue
                n = b
                while D[n] > D[a]:
                    shapes.append(n)
                    faces.append(outer)
                    n = parent[n]
    return np.array(shapes, dtype=np.int64), np.array(faces, dtype=np.int64)


def level_lines(img: np.ndarray) -> tuple[np.ndarray, LevelLines]:
    """Compute the level-line map and the level lines of the tree of shapes.

    The image is first padded with a median border. Every shape of the tree
    has its border drawn along the 0- and 1-faces of the Khalimsky grid.
    Everything is cropped to the original domain and expressed in its
    coordinates: the face at row ``i`` and column ``j`` of the returned
    ``F`` is at ``(x, y) = (j / 2, i / 2)``. Segments leaving the domain are
    dropped.

    Parameters
    ----------
    img : numpy.ndarray
        Non-empty two-dimensional ``uint8`` image.

    Returns
    -------
    F : numpy.ndarray
        Level-line map on the immersed grid of the original image.
    lines : dict[int, tuple[numpy.ndarray, numpy.ndarray]]
        For each inclusion depth, the ``x`` and ``y`` coordinates of the
        level lines of that depth. Segments are separated by NaN.
    """
    m, M = immersion(add_median_border(img))
    F, D = lldt(m, M, (0, 0))
    parent, R = max_tree(D)
    height, width = D.shape
    flat_parent, flat_D = parent.ravel(), D.ravel()
    node = _canonical(flat_parent, flat_D)
    depth = _depths(flat_parent, node, R)
    shapes, faces = _border_faces(flat_parent, node, flat_D, height, width)

    keys = np.unique(shapes * D.size + faces)
    shapes, faces = keys // D.size, keys % D.size
    columns = faces % width
    lines: dict[int, list[np.ndarray]] = {}
    for step, valid in ((1, columns < width - 1), (width, faces + width < D.size)):
        neighbors = faces[valid] + step
        wanted = shapes[valid] * D.size + neighbors
        index = np.searchsorted(keys, wanted).clip(max=keys.size - 1)
        linked = keys[index] == wanted
        starts, ends = faces[valid][linked], neighbors[linked]
        owner = depth[shapes[valid][linked]]
        for d in np.unique(owner):
            s, e = starts[owner == d], ends[owner == d]
            lines.setdefault(int(d), []).append(np.stack([s, e]))

    result: LevelLines = {}
    for d, chunks in lines.items():
        ends = np.concatenate(chunks, axis=1)
        rows, columns = ends // width - 2, ends % width - 2
        inside = (
            (0 <= rows)
            & (rows < F.shape[0] - 4)
            & (0 <= columns)
            & (columns < F.shape[1] - 4)
        ).all(axis=0)
        ends, rows, columns = ends[:, inside], rows[:, inside], columns[:, inside]
        if not ends.shape[1]:
            continue
        x = np.full((3, ends.shape[1]), np.nan)
        y = np.full((3, ends.shape[1]), np.nan)
        x[:2], y[:2] = columns / 2, rows / 2
        result[d] = (x.T.ravel(), y.T.ravel())
    return F[2:-2, 2:-2], result
