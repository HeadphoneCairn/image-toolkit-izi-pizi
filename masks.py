"""masks: boolean masks, np.where and fancy indexing (NumPy lesson 2).

Conventions for all functions in this file:
- A colour image is a uint8 array of shape (height, width, 3), a grey image of shape (height, width).
- A mask is a bool array of shape (height, width): True for the pixels that are selected.
- A function never changes its input.

NOTE: I would prefer to do many verifications of input parameters (types), but it isn't specified,
      so I guess the calling code will behave nicely.
"""
import numpy as np

def threshold(grey, level):
    """Select the bright pixels of a grey image.

    Parameters
        grey: uint8 array of shape (h, w).
        level: an integer 0 - 255.
    Returns
        A new bool array of shape (h, w): True where the value is at least level (>=), False elsewhere.
    """
    return grey >= level


def colour_mask(image, colour, tolerance):
    """Select the pixels that have (almost) a given colour.

    Parameters
        image: uint8 array of shape (h, w, 3).
        colour: three integers 0 - 255 (red, green, blue), as a tuple or list.
        tolerance: an integer >= 0.
    Returns
        A new bool array of shape (h, w): True where ALL three channels differ at most tolerance from colour
        (|red - colour[0]| <= tolerance and the same for green and blue). tolerance 0 selects exactly that colour.
        Watch out: subtracting uint8 values wraps around.
    """
    image16 = image.astype(np.int16) # convert to SIGNED 16 bit
    mask = np.abs(image16 - colour) <= tolerance # use broadcasting
    return mask.all(axis=2)


def apply_mask(image, mask, colour):
    """Paint the selected pixels in one colour.

    Parameters
        image: uint8 array of shape (h, w, 3).
        mask: bool array of shape (h, w).
        colour: three integers 0 - 255 (red, green, blue).
    Returns
        A copy of image (uint8, shape (h, w, 3)) in which every pixel where mask is True has the value colour;
        the other pixels are unchanged.
    Raises
        ValueError if mask does not have the shape (h, w) of the image.
    """
    if  mask.shape != image.shape[0:2]:
        raise ValueError(f"mask dimensions {mask.shape} do not correspond to image dimensions {image.shape[0:2]}")
    result = image.copy()
    result[mask] = colour  # if colour is not uint8, this will fail with a OverflowError
    return result


def green_screen(foreground, background, tolerance=80):
    """Replace the green background of a photo by another image.

    Parameters
        foreground: uint8 array of shape (h, w, 3): the photo in front of a green screen.
        background: uint8 array of exactly the same shape: the new background.
        tolerance: an integer >= 0, default 80.
    Returns
        A copy of foreground (uint8, shape (h, w, 3)) in which every green pixel gets the value of the pixel of
        background at the same row and column. A pixel is green when colour_mask(foreground, (0, 255, 0),
        tolerance) is True for that pixel; the other pixels are unchanged.
    Raises
        ValueError if the two images do not have the same shape.
    """
    if  foreground.shape != background.shape:
        raise ValueError(f"foreground dimensions {foreground.shape} do not correspond to background dimensions {background.shape}")
    mask = colour_mask(foreground, (0, 255, 0), tolerance)
    result = foreground.copy()
    result[mask] = background[mask]
    return result


def bounding_box(mask):
    """The smallest rectangle around all True values of a mask.

    Parameters
        mask: bool array of shape (h, w).
    Returns
        A tuple (top, bottom, left, right) of four Python ints: the first and the LAST row, and the first and the
        LAST column that contain a True value (bottom and right are included, not 'one past').
        Example: a mask with True only at row 2, column 3 gives (2, 2, 3, 3).
        None if the mask contains no True value.
    """
    if not mask.any():
        return None
    top = np.unravel_index(mask.argmax(), mask.shape)[0]
    bottom = mask.shape[0] - 1 - np.unravel_index(mask[::-1].argmax(), mask.shape)[0]
    left = np.unravel_index(mask.T.argmax(), mask.T.shape)[0]
    right = mask.shape[1] - 1 - np.unravel_index(mask.T[::-1].argmax(), mask.T.shape)[0]
    return top.item(), bottom.item(), left.item(), right.item()


def posterize(image, levels):
    """The 'poster' effect: every channel keeps only `levels` different values instead of 256.

    The idea: divide the range 0 - 255 into `levels` bands of equal width, and replace every value by the
    LOWEST value of its band. Smooth colour transitions then become flat areas, like on a printed poster.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
        levels: an integer from 2 to 256 (both included): the number of values that remain per channel.
    Returns
        A new uint8 array with the same shape as image. Every value v (in every channel) is replaced as follows:
            step     = 256 // levels               the width of a band
            band     = v // step                   the number of the band of v: 0, 1, 2, ...
            band     = min(band, levels - 1)       values at the top that do not fill a whole band belong to
                                                   the last band
            new v    = band * step                 the lowest value of that band
        Example, levels = 4 (step 64):   0 - 63 -> 0,   64 - 127 -> 64,   128 - 191 -> 128,   192 - 255 -> 192
        Example, levels = 3 (step 85):   0 - 84 -> 0,   85 - 169 -> 85,   170 - 255 -> 170
                                         (255 // 85 = 3, but there is no band 3: 255 goes to band 2)
        levels = 256 (step 1) leaves the image unchanged.
    How (no loops):
        Compute the new value for all 256 possible values at once, starting from np.arange(256): that gives a
        lookup table `table` of 256 uint8 values, where table[v] is the new value of v. Then table[image]
        (fancy indexing) replaces every value of the image in one step.
    Raises
        ValueError if levels is smaller than 2 or larger than 256.
    """
    if  levels < 2 or levels > 256:
        raise ValueError(f"levels should be between 2 and 256, inclusive")
    step = 256 // levels
    table = np.minimum(np.arange(256, dtype=np.uint8) // step, levels - 1) * step
    return table[image]