"""colour: vectorised calculations, clipping and broadcasting (NumPy lessons 1 and 2).

Conventions for all functions in this file:
- They receive uint8 images: colour (height, width, 3) or grey (height, width), unless the docstring says
  'only colour'.
- They return a NEW uint8 array with the SAME shape as the input.
- Every result is rounded with np.round and clipped to 0 - 255: a value may never wrap around
  (in uint8, 250 + 10 = 4 and 5 - 10 = 251). Calculate in a larger dtype (int16 or float), then convert.
- A function never changes its input.
"""
import numpy as np

SEPIA = np.array([[0.393, 0.769, 0.189],
                  [0.349, 0.686, 0.168],
                  [0.272, 0.534, 0.131]])


def adjust_brightness(image, amount):
    """Make the image lighter or darker by adding the same number to every value.

    Parameters
        image: uint8 array, colour or grey.
        amount: an integer, positive (lighter) or negative (darker).
    Returns
        A new uint8 array, same shape: new = old + amount, clipped to 0 - 255 (250 + 10 -> 255, 5 - 10 -> 0).
    """
    return np.clip(image.astype(np.int16) + amount, 0, 255).astype(np.uint8)


def adjust_contrast(image, factor):
    """Change the contrast around the middle value 128.

    Parameters
        image: uint8 array, colour or grey.
        factor: a number >= 0. Larger than 1: more contrast; between 0 and 1: less; 0: everything becomes 128.
    Returns
        A new uint8 array, same shape: new = 128 + factor * (old - 128), rounded with np.round and clipped to
        0 - 255. Example with factor 2: 128 -> 128, 150 -> 172, 200 -> 255, 50 -> 0.
    """
    return np.clip((128 + factor * (image.astype(np.int16) - 128)).round(), 0, 255).astype(np.uint8)
    

def invert(image):
    """The negative of the image.

    Parameters
        image: uint8 array, colour or grey.
    Returns
        A new uint8 array, same shape: new = 255 - old (0 -> 255, 255 -> 0, 100 -> 155).
    """
    return (255 - image.astype(np.int16)).clip(0, 255).astype(np.uint8)


def gamma(image, g):
    """Gamma correction: make the mid tones lighter (g < 1) or darker (g > 1); 0 and 255 stay the same.

    Parameters
        image: uint8 array, colour or grey.
        g: a number larger than 0.
    Returns
        A new uint8 array, same shape: new = 255 * (old / 255) ** g, rounded with np.round.
        Example with g = 0.5: 64 -> 128.
    Raises
        ValueError if g <= 0.
    """
    if g <= 0:
        raise ValueError("g must be larger than 0")
    return np.round(255 * (image / 255) ** g).astype(np.uint8)


def tint(image, factors):
    """Give the image a colour tint by multiplying every channel by its own factor.

    Parameters
        image: uint8 array of shape (h, w, 3) (only colour).
        factors: three numbers (factor_red, factor_green, factor_blue), as a tuple or list.
    Returns
        A new uint8 array of shape (h, w, 3): new red = factor_red * old red, and so on for green and blue;
        rounded with np.round and clipped to 0 - 255. Use broadcasting, no loop over the pixels or the channels.
    """
    result = image * np.array(factors)
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def sepia(image):
    """The sepia effect ('old photo') of a colour image.

    Parameters
        image: uint8 array of shape (h, w, 3) (only colour).
    Returns
        A new uint8 array of shape (h, w, 3). For every pixel, with r, g, b its old values:
            new red   = 0.393 r + 0.769 g + 0.189 b
            new green = 0.349 r + 0.686 g + 0.168 b
            new blue  = 0.272 r + 0.534 g + 0.131 b
        (the rows of the matrix SEPIA), rounded with np.round and clipped to 0 - 255.
        Example: the pixel (100, 100, 100) becomes (135, 120, 94). Use broadcasting, no loop over the pixels.
    """
    pixels = image.astype(np.float32)

    red = SEPIA[0, 0] * pixels[:, :, 0] + SEPIA[0, 1] * pixels[:, :, 1] + SEPIA[0, 2] * pixels[:, :, 2]
    green = SEPIA[1, 0] * pixels[:, :, 0] + SEPIA[1, 1] * pixels[:, :, 1] + SEPIA[1, 2] * pixels[:, :, 2]
    blue = SEPIA[2, 0] * pixels[:, :, 0] + SEPIA[2, 1] * pixels[:, :, 1] + SEPIA[2, 2] * pixels[:, :, 2]

    result = np.stack((red, green, blue), axis=2)
    return np.round(result).clip(0, 255).astype(np.uint8)


def blend(a, b, alpha):
    """Mix two images of the same shape.

    Parameters
        a, b: uint8 arrays with the same shape, colour or grey.
        alpha: the weight of a, a number from 0 to 1 (both included). 1 gives a, 0 gives b, 0.5 the average.
    Returns
        A new uint8 array, same shape: new = alpha * a + (1 - alpha) * b, rounded with np.round.
    Raises
        ValueError if the shapes differ or if alpha is smaller than 0 or larger than 1.
    """
    if a.shape != b.shape:
        raise ValueError("The shapes are different")
    if not (0 <= alpha <= 1):
        raise ValueError("alpha must be between 0 and 1")
    result = alpha * a + (1 - alpha) * b
    return np.round(result).astype(np.uint8)
