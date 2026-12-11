"""Loading and saving images (given: do not change this file).

load(path) returns a uint8 array of shape (height, width, 3). save(image, path) writes a uint8 array of shape
(height, width, 3) or (height, width) as a PNG file. Open the PNG files in output/ to look at your results.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def load(path):
    """Load an image file as a uint8 NumPy array of shape (height, width, 3)."""
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def save(image, path):
    """Save a uint8 array (height, width, 3) or (height, width) as an image file. Returns the path."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError(f'save needs a uint8 array with 2 or 3 dimensions, got {image.dtype} {image.shape}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path
