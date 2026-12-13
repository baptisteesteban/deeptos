"""Add a median-valued border to a grayscale image."""

import numpy as np


def add_median_border(image: np.ndarray) -> np.ndarray:
    """Pad a grayscale image with a one-pixel median-valued border.

    The median is selected from the unique perimeter pixels. For an even
    number of pixels, the upper of the two central values is used.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty two-dimensional image with dtype ``uint8``.

    Returns
    -------
    numpy.ndarray
        A new ``uint8`` image with a one-pixel border on each side.

    Raises
    ------
    ValueError
        If ``image`` is not two-dimensional or has an empty dimension.
    TypeError
        If ``image`` is masked or does not have dtype ``uint8``.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if np.ma.isMaskedArray(image):
        raise TypeError("image must be an unmasked NumPy array")
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be non-empty")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")

    border_mask = np.zeros(image.shape, dtype=np.bool_)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_values = np.sort(image[border_mask])
    border_value = border_values[border_values.size // 2]

    result = np.full(
        (image.shape[0] + 2, image.shape[1] + 2),
        border_value,
        dtype=np.uint8,
    )
    result[1:-1, 1:-1] = image
    return result
