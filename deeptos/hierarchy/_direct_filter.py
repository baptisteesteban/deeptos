"""Directly filter a max-tree using component attributes."""

import numpy as np
from numba import njit


@njit(cache=True)
def _direct_filter_core(
    values: np.ndarray,
    parents: np.ndarray,
    traversal: np.ndarray,
    attributes: np.ndarray,
    threshold: int,
) -> np.ndarray:
    """Reconstruct an image using validated intp attributes.

    Parameters
    ----------
    values : numpy.ndarray
        Flat image values.
    parents : numpy.ndarray
        Flat parent indices with dtype ``numpy.intp``.
    traversal : numpy.ndarray
        Parent-before-child pixel order with dtype ``numpy.intp``.
    attributes : numpy.ndarray
        Flat component attributes with dtype ``numpy.intp``.
    threshold : int
        Integer filtering threshold.

    Returns
    -------
    numpy.ndarray
        Flat filtered image with the same dtype as ``values``.
    """
    output = np.empty(values.size, dtype=values.dtype)
    root = traversal[0]
    if attributes[root] < threshold:
        output[root] = 0
    else:
        output[root] = values[root]

    for order in range(1, traversal.size):
        pixel = traversal[order]
        ancestor = parents[pixel]
        if values[pixel] == values[ancestor] or attributes[pixel] < threshold:
            output[pixel] = output[ancestor]
        else:
            output[pixel] = values[pixel]

    return output


def direct_filter(
    image: np.ndarray,
    parent: np.ndarray,
    R: np.ndarray,
    attributes: np.ndarray,
    threshold: float | np.integer | np.floating,
) -> np.ndarray:
    """Reconstruct an image by directly filtering max-tree components.

    ``parent`` and ``R`` must be a valid tree for ``image`` as returned by
    :func:`deeptos.hierarchy.max_tree`. Each canonical component is kept when
    its attribute is at least ``threshold``. Attributes need not be monotone:
    a passing descendant is retained even when its ancestor fails.

    A failing root is reconstructed as zero. For negative-valued images,
    zero is not necessarily a lower intensity than the original root.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty two-dimensional finite real image used to build the tree.
    parent : numpy.ndarray
        Parent indices with the image shape, in C-order flattened coordinates.
    R : numpy.ndarray
        One-dimensional traversal with each parent before its children.
    attributes : numpy.ndarray
        Finite real integer or floating-point values with the image shape.
        Only values at canonical nodes participate in filtering.
    threshold : int or float
        Finite real threshold; equality passes the criterion.

    Returns
    -------
    numpy.ndarray
        A new filtered image with the same shape and dtype as ``image``.

    Raises
    ------
    TypeError
        If ``image``, ``parent``, ``R``, ``attributes``, or ``threshold`` has
        an unsupported type.
    ValueError
        If ``image`` or ``parent`` has an invalid shape or values,
        ``attributes`` has the wrong shape or contains non-finite values,
        ``R`` is not a traversal permutation, or ``threshold`` is not finite.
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
    if not isinstance(parent, np.ndarray) or np.ma.isMaskedArray(parent):
        raise TypeError("parent must be an unmasked NumPy array")
    parent = np.asarray(parent)
    if parent.shape != image.shape:
        raise ValueError("parent must have the same shape as image")
    if parent.dtype.kind not in "iu":
        raise TypeError("parent must have an integer dtype")
    if not isinstance(R, np.ndarray) or np.ma.isMaskedArray(R):
        raise TypeError("R must be an unmasked NumPy array")
    R = np.asarray(R).reshape(-1) if isinstance(R, np.matrix) else np.asarray(R)
    if R.ndim != 1 or R.size != image.size:
        raise ValueError("R must be a traversal permutation")
    if R.dtype.kind not in "iu":
        raise TypeError("R must have an integer dtype")
    parents_raw = parent.ravel(order="C")
    traversal_raw = R
    if (
        np.any(traversal_raw < 0)
        or np.any(traversal_raw >= image.size)
        or np.unique(traversal_raw).size != image.size
    ):
        raise ValueError("R must contain each C-order pixel index exactly once")
    if np.any(parents_raw < 0) or np.any(parents_raw >= image.size):
        raise ValueError("parent indices must refer to pixels in image")
    parents = parents_raw.astype(np.intp, copy=False)
    traversal = traversal_raw.astype(np.intp, copy=False)
    if not isinstance(attributes, np.ndarray) or np.ma.isMaskedArray(attributes):
        raise TypeError("attributes must be an unmasked NumPy array")
    attributes = np.asarray(attributes)
    if attributes.dtype.kind not in "iuf":
        raise TypeError("attributes must have a real integer or floating-point dtype")
    if attributes.shape != image.shape:
        raise ValueError("attributes must have the same shape as image")
    if not np.all(np.isfinite(attributes)):
        raise ValueError("attributes must contain only finite values")
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise TypeError("threshold must be a real integer or floating-point scalar")
    if isinstance(threshold, (float, np.floating)) and not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if isinstance(threshold, np.generic):
        threshold = threshold.item()

    def _below_threshold(value: float | np.floating) -> bool:
        """Compare extended-precision floats with integers without rounding."""
        if isinstance(value, np.floating) and isinstance(threshold, int):
            numerator, denominator = value.as_integer_ratio()
            return numerator < threshold * denominator
        if isinstance(value, int) and isinstance(threshold, np.floating):
            numerator, denominator = threshold.as_integer_ratio()
            return value * denominator < numerator
        return bool(value < threshold)

    values = image.ravel(order="C")
    attribute_values = attributes.ravel(order="C")
    if (
        attributes.dtype == np.dtype(np.intp)
        and isinstance(threshold, int)
        and np.iinfo(np.intp).min <= threshold <= np.iinfo(np.intp).max
        and (image.dtype.kind != "f" or image.dtype.itemsize in (4, 8))
    ):
        output = _direct_filter_core(
            values,
            parents,
            traversal,
            attribute_values,
            threshold,
        )
        return output.reshape(image.shape)

    output = np.empty(image.size, dtype=image.dtype)
    root = int(traversal[0])
    output[root] = (
        0 if _below_threshold(attribute_values[root].item()) else values[root]
    )

    for pixel in traversal[1:]:
        ancestor = parents[pixel]
        if values[pixel] == values[ancestor] or _below_threshold(
            attribute_values[pixel].item()
        ):
            output[pixel] = output[ancestor]
        else:
            output[pixel] = values[pixel]

    return output.reshape(image.shape)
