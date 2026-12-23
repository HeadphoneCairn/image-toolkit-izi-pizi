"""basics: dtypes, shapes, indexing and slicing (NumPy lesson 1).

Conventions for all functions in this file:
- A colour image is a NumPy array of shape (height, width, 3), a grey image of shape (height, width).
- The dtype is uint8 (values 0 - 255) unless the docstring says otherwise.
- A function never changes its input. 'copy' in a docstring means: the result shares no memory with the input
  (changing the result must not change the input). 'may be a view' means: a view is allowed.
"""
import numpy as np


def to_float(image):
    """Convert a uint8 image to floats between 0.0 and 1.0.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
    Returns
        A new float64 array with the SAME shape as image: every value divided by 255
        (0 -> 0.0, 255 -> 1.0, 51 -> 0.2).
    """
    result = image.astype(np.float64)
    return result / 255


def to_uint8(image):
    """Convert a float image (normally 0.0 - 1.0) back to uint8.

    Parameters
        image: float array of any shape, colour or grey. Values may be outside 0.0 - 1.0.
    Returns
        A new uint8 array with the SAME shape as image. Values below 0.0 are first set to 0.0, values above 1.0
        to 1.0 (clip); then multiply by 255 and round with np.round (0.5 -> 128, 1.0 -> 255, -0.3 -> 0, 7.0 -> 255).
    """
    result = np.clip(image, 0, 1)
    result = result * 255
    result = np.round(result)
    return result.astype(np.uint8)


def to_grey(image):
    """Convert a colour image to a grey image.

    Parameters
        image: uint8 array of shape (h, w, 3).
    Returns
        A new uint8 array of shape (h, w) (the channel axis disappears). Every pixel is
        grey = 0.299 * red + 0.587 * green + 0.114 * blue, rounded with np.round.
        Example: the pixel (255, 255, 255) becomes 255, the pixel (255, 0, 0) becomes 76.
    """
    grey = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    return grey.round().astype(np.uint8)  # clip is not needed


def crop(image, top, left, height, width):
    """Cut a rectangle out of the image.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
        top, left: row and column (integers) of the top-left pixel of the rectangle.
        height, width: number of rows and columns of the rectangle (integers).
    Returns
        An array of shape (height, width, 3) for a colour image or (height, width) for a grey image, with the same
        dtype: the rows top .. top + height - 1 and the columns left .. left + width - 1. The result may be a view.
    Raises
        ValueError if height or width is smaller than 1, if top or left is negative, or if the rectangle does not
        fit completely inside the image (top + height > h or left + width > w).
    """
    if height < 1 or width < 1: 
        raise ValueError('height and width must be at least 1')
    if top < 0 or left < 0:
        raise ValueError('top and left must be at least 0')
    if top + height > image.shape[0] or left + width > image.shape[1]:
        raise ValueError('the rectangle doesn\'t completely fit inside the image')
    return image[top:top+height, left:left+width]  # return a view


def flip(image, direction):
    """Mirror the image.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
        direction: the string 'horizontal' (left and right swap: the first column becomes the last) or
            'vertical' (upside down: the first row becomes the last). Exactly these strings, lower case.
    Returns
        A copy with the same shape and dtype as image.
    Raises
        ValueError for any other direction.
    """
    if direction != 'horizontal' and direction != 'vertical':
        raise ValueError('only \'horizontal\' and \'vertical\' are supported as direction')
    if direction == 'horizontal':
        return image[:, ::-1].copy()
    else:
        return image[::-1].copy()


def rotate90(image):
    """Rotate the image 90 degrees clockwise.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
    Returns
        A copy of shape (w, h, 3) or (w, h), same dtype. The top row of the input becomes the right column of the
        result; the left column of the input becomes the top row (read from bottom to top).
        Example: [[1, 2, 3],      becomes   [[4, 1],
                  [4, 5, 6]]                  [5, 2],
                                              [6, 3]]
        Do not use np.rot90: combine a transpose (swap the first two axes) and a flip.
    """
    return np.flip(image.swapaxes(0, 1), axis=1).copy()

def thumbnail(image, factor):
    """A smaller version of the image: every factor-th row and every factor-th column.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
        factor: an integer of at least 1.
    Returns
        A copy with the rows 0, factor, 2 * factor, ... and the same columns, same dtype. The shape is
        (ceil(h / factor), ceil(w / factor)) followed by (3,) for a colour image. factor 1 gives a copy of the image.
    Raises
        ValueError if factor is not an integer (e.g. 1.5) or is smaller than 1.
    """
    if not isinstance(factor, int) or factor < 1:
        raise ValueError("factor must be an integer of at least 1")
    return image[::factor, ::factor].copy()

def side_by_side(left, right, gap=0):
    """Put two images next to each other, with white columns between them.

    Parameters
        left, right: uint8 arrays, both colour (h, w1, 3) and (h, w2, 3) or both grey (h, w1) and (h, w2).
        gap: number of white columns (value 255 in every channel) between the images; default 0.
    Returns
        A new uint8 array of shape (h, w1 + gap + w2, 3) for colour or (h, w1 + gap + w2) for grey: left, then gap
        white columns, then right.
    Raises
        ValueError if the heights differ or if one image is colour and the other grey.
    """
    if left.shape[0] != right.shape[0]:
        raise ValueError("heights of the images must match")
    if left.shape[2:] != right.shape[2:]:
        raise ValueError("both images must be either colour or grey")
    
    white = np.full((left.shape[0], gap, *left.shape[2:]), 255, dtype=np.uint8)
    return np.concatenate([left, white, right], axis=1)