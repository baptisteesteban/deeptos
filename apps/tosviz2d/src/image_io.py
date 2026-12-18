"""Decoding of images uploaded through the browser."""

import base64
import io

import numpy as np
from PIL import Image, UnidentifiedImageError


def decode_upload(contents: str) -> np.ndarray:
    """Decode a ``dcc.Upload`` data URL into a 2D uint8 grayscale array.

    Parameters
    ----------
    contents : str
        Data URL of the form ``data:<mime>;base64,<payload>``.

    Returns
    -------
    numpy.ndarray
        Two-dimensional ``uint8`` image.

    Raises
    ------
    ValueError
        If the payload is not an 8-bit grayscale image.
    """
    try:
        _, payload = contents.split(",", 1)
        img = Image.open(io.BytesIO(base64.b64decode(payload)))
        img.load()
    except (ValueError, UnidentifiedImageError) as e:
        raise ValueError("The file is not a readable image.") from e
    if img.mode != "L":
        raise ValueError(
            f"Only 8-bit grayscale images are supported (got mode '{img.mode}')."
        )
    return np.asarray(img, dtype=np.uint8)
