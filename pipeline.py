"""pipeline: combine the functions of the whole group (shared file).

This file contains three things:
- RECIPES: a dictionary of named "recipes" (photo filters). Every member adds ONE own recipe.
- apply_recipe: runs one recipe on an image.
- contact_sheet: puts a list of images in a grid, so all results can be seen in one picture.

main.py uses all three: it applies every recipe of RECIPES to images/portrait.png, saves every result as
output/recipe_<name>.png, and finally puts all results on output/contact_sheet.png.

Everybody edits this file, so expect a merge conflict when you add your recipe: that is part of the assignment
(solve it by keeping all recipes). Loops over the steps of a recipe and over the images of a contact sheet are
allowed here; loops over pixels are not.
"""
import math
import numpy as np

import basics
import colour
import masks
import stats

# RECIPES - the photo filters of the group
#
# A recipe is a list of steps that are applied one after the other to an image (see apply_recipe).
# RECIPES is a dictionary:   name of the recipe (a string)  ->  list of steps.
# Every step is a tuple of two elements:   (function, dictionary of keyword arguments)
#   - function: the function ITSELF, without parentheses and without arguments, e.g. colour.sepia
#     (not colour.sepia(...)). Always write the module name in front: basics., colour., masks. or stats.
#   - the dictionary: the OTHER arguments of the function, by their parameter name, e.g. {'factor': 1.2}.
#     Use {} when the function needs no other arguments. The image itself is NOT in the dictionary:
#     apply_recipe passes it as the first argument.
#
# Example: the step (colour.adjust_contrast, {'factor': 1.2}) means: image = colour.adjust_contrast(image, factor=1.2)
# and the recipe
#     'vintage': [(colour.sepia, {}), (colour.adjust_contrast, {'factor': 1.2}), (basics.thumbnail, {'factor': 2})]
# means: image = basics.thumbnail(colour.adjust_contrast(colour.sepia(image), factor=1.2), factor=2)
#
# Requirements for your own recipe (checked by the grader):
#   - at least 2 steps, using functions of at least 2 different modules (basics, colour, masks, stats);
#   - it runs without error on a colour uint8 image, and the final result is a uint8 image.
# Tips:
#   - Only use functions that take an image and return an image, e.g. not threshold (returns a mask),
#     histogram or brightness_stats (return numbers), to_float (returns floats).
#   - Every step must accept the result of the previous step: after basics.to_grey the image is grey, so
#     colour-only functions (tint, sepia, colour_mask, ...) can no longer follow.
#   - The name becomes a file name (output/recipe_<name>.png): use lower case, no spaces, e.g. 'cold_mirror'.
#   - Your recipe only runs when all the functions it uses are on main; until then main.py skips it.
RECIPES = {
    'negative': [(colour.invert, {})],
    # add the recipes of the group below: one line per member
    # Tobias recipe
    'sepia_rotate': [(colour.sepia, {}), (basics.rotate90, {})],
    # Piet recipe
    'grey_poster': [(basics.flip, {'direction': 'horizontal'}), (colour.adjust_brightness, {'amount': 50}), (colour.gamma, {'g': 1.2}), (masks.posterize, {'levels': 2}), (basics.to_grey, {})],
    # Tetiana recipe
    'mono_negative': [(colour.invert, {}), (basics.to_grey, {})],
}


def apply_recipe(image, steps):
    """Apply a recipe to an image: run the steps one after the other.

    Parameters
        image: uint8 array, colour (h, w, 3) or grey (h, w).
        steps: a list of tuples (function, kwargs), as in RECIPES: function is a function, kwargs a dictionary
            with the other arguments of that function. The list may be empty.
    Returns
        The image after the last step. The first step receives the input image, every next step receives the
        result of the previous step:
            result = image
            step 1:  result = function_1(result, **kwargs_1)
            step 2:  result = function_2(result, **kwargs_2)
            ...
        (**kwargs passes the dictionary as keyword arguments: f(x, **{'factor': 2}) is f(x, factor=2).)
        The shape and dtype of the result are whatever the last function returns (rotate90 changes the shape,
        thumbnail makes it smaller). With an empty list of steps: a copy of image.
    Example
        apply_recipe(photo, [(colour.invert, {}), (basics.thumbnail, {'factor': 2})])
        returns the same as basics.thumbnail(colour.invert(photo), factor=2).
    Rules
        The input image must not change. A loop over the steps is allowed (and needed).
    """
    result = image.copy()
    for function, kwargs in steps:
        result = function(result, **kwargs)
    return result


def contact_sheet(images, columns, gap=4, background=255):
    """Put a list of images in a grid ('contact sheet'): one new uint8 colour image.

    The idea: a grid of equal cells, `columns` cells per row, separated by a border of `gap` pixels. Every image
    is placed in its own cell, in the top-left corner; everything else gets the colour `background`.

    Parameters
        images: a non-empty list of uint8 images, colour (h, w, 3) or grey (h, w); the sizes may differ.
        columns: the number of cells per row, an integer >= 1.
        gap: the number of pixels between the cells AND around the outside of the grid; default 4.
        background: the value (0 - 255) of every pixel that is not part of an image, in all three channels;
            default 255 (white).
    Returns
        A new uint8 array of shape (height, width, 3), computed as follows:
            cell_height = the height of the highest image
            cell_width  = the width of the widest image
            rows        = the smallest number of rows that holds all images (5 images in 2 columns: 3 rows)
            height      = rows * cell_height + (rows + 1) * gap
            width       = columns * cell_width + (columns + 1) * gap
        - Grey images are first converted to colour by repeating the grey value in the three channels.
        - The images fill the grid row by row, in the order of the list: image number i (counting from 0) is in
          grid row i // columns and grid column i % columns.
        - The top-left pixel of that image is at pixel row gap + grid_row * (cell_height + gap) and pixel column
          gap + grid_column * (cell_width + gap). An image smaller than its cell leaves background to its right
          and below it. Empty cells at the end of the last row stay background.
    Example
        images: a colour image of 3 x 4 pixels, a grey image of 2 x 5, a colour image of 4 x 2; columns 2; gap 1.
        cell 4 x 5, 2 rows -> result of shape (2 * 4 + 3 * 1, 2 * 5 + 3 * 1, 3) = (11, 13, 3):
            image 0 starts at pixel (1, 1), image 1 at (1, 7), image 2 at (6, 1); the 4th cell stays empty.
    Rules
        A loop over the images is allowed; no loops over pixels. The images in the list must not change.
    Raises
        ValueError if images is empty or columns < 1.
    """
    if len(images) == 0:
        raise ValueError('expected at least one image')
    if columns < 1:
        raise ValueError('expected at least one column')
    cell_height = max([image.shape[0] for image in images])
    cell_width = max([image.shape[1] for image in images])
    rows = math.ceil(len(images) / columns)
    height = rows * cell_height + (rows + 1) * gap
    width = columns * cell_width + (columns + 1) * gap
    result = np.full((height, width, 3), background, dtype=np.uint8)
    for i, image in enumerate(images):
        src = np.stack([image, image, image],
                       axis=2) if image.ndim == 2 else image
        grid_row = i // columns
        grid_column = i % columns
        top = gap + grid_row * (cell_height + gap)
        left = gap + grid_column * (cell_width + gap)
        result[top:top+src.shape[0], left:left+src.shape[1]] = src
    return result
