"""Directly filter a max-tree using component attributes."""

import numpy as np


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
        If ``attributes`` or ``threshold`` has an unsupported type.
    ValueError
        If ``attributes`` has the wrong shape or contains non-finite values,
        or if ``threshold`` is not finite.
    """
    if not isinstance(attributes, np.ndarray) or np.ma.isMaskedArray(attributes):
        raise TypeError("attributes must be an unmasked NumPy array")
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
    parents = parent.ravel(order="C")
    attribute_values = attributes.ravel(order="C")
    output = np.empty(image.size, dtype=image.dtype)
    root = R[0]
    output[root] = (
        0 if _below_threshold(attribute_values[root].item()) else values[root]
    )

    for pixel in R[1:]:
        ancestor = parents[pixel]
        if values[pixel] == values[ancestor] or _below_threshold(
            attribute_values[pixel].item()
        ):
            output[pixel] = output[ancestor]
        else:
            output[pixel] = values[pixel]

    return output.reshape(image.shape)
