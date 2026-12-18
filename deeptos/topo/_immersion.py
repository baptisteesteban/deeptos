"""Immerse a grayscale image into interval-valued Khalimsky-grid arrays."""

import numpy as np


def immersion(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create the interval-valued immersion of a grayscale image.

    Parameters
    ----------
    img : numpy.ndarray
        Non-empty two-dimensional image with dtype ``uint8``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The minimum and maximum interval value arrays ``m`` and ``M``, each
        with shape ``(2 * height - 1, 2 * width - 1)`` and dtype ``uint8``.

    Raises
    ------
    ValueError
        If ``img`` is not two-dimensional or has an empty dimension.
    TypeError
        If ``img`` is masked or does not have dtype ``uint8``.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("img must be a NumPy array")
    if np.ma.isMaskedArray(img):
        raise TypeError("img must be an unmasked NumPy array")
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError("img must be two-dimensional")
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("img dimensions must be non-empty")
    if img.dtype != np.uint8:
        raise TypeError("img must have dtype uint8")

    height, width = img.shape
    output_shape = (2 * height - 1, 2 * width - 1)
    m = np.empty(output_shape, dtype=np.uint8)
    M = np.empty(output_shape, dtype=np.uint8)

    m[::2, ::2] = img
    M[::2, ::2] = img

    horizontal_min = np.minimum(img[:, :-1], img[:, 1:])
    horizontal_max = np.maximum(img[:, :-1], img[:, 1:])
    m[::2, 1::2] = horizontal_min
    M[::2, 1::2] = horizontal_max

    vertical_min = np.minimum(img[:-1, :], img[1:, :])
    vertical_max = np.maximum(img[:-1, :], img[1:, :])
    m[1::2, ::2] = vertical_min
    M[1::2, ::2] = vertical_max

    top_left = img[:-1, :-1]
    top_right = img[:-1, 1:]
    bottom_left = img[1:, :-1]
    bottom_right = img[1:, 1:]
    m[1::2, 1::2] = np.minimum(
        np.minimum(top_left, top_right),
        np.minimum(bottom_left, bottom_right),
    )
    M[1::2, 1::2] = np.maximum(
        np.maximum(top_left, top_right),
        np.maximum(bottom_left, bottom_right),
    )

    return m, M
