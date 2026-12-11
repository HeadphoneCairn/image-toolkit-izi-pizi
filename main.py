"""Run the whole image toolkit on the images in images/ and write the results to output/ (given).

    python main.py

Functions that are not implemented yet are skipped. When everything works, the last line is
'All steps ran.' and output/contact_sheet.png shows all results.
"""
from pathlib import Path

import basics
import colour
import masks
import pipeline
import stats
from image_io import load, save

HERE = Path(__file__).parent
IMAGES = HERE / 'images'
OUTPUT = HERE / 'output'
skipped = []


def step(title, function, *args):
    """Run one step; a function that is not implemented yet is skipped."""
    try:
        result = function(*args)
    except NotImplementedError:
        print(f'--   {title}: not implemented yet')
        skipped.append(title)
        return None
    print(f'ok   {title}')
    return result


def main():
    photo = load(IMAGES / 'portrait.png')
    results = [photo]

    for name, steps in pipeline.RECIPES.items():
        image = step(f'recipe {name}', pipeline.apply_recipe, photo, steps)
        if image is not None:
            save(image, OUTPUT / f'recipe_{name}.png')
            results.append(image)

    composed = step('green screen', masks.green_screen, load(IMAGES / 'greenscreen.png'),
                    load(IMAGES / 'background.png'))
    if composed is not None:
        save(composed, OUTPUT / 'green_screen.png')
        results.append(composed)

    grey = step('grey', basics.to_grey, photo)
    if grey is not None:
        save(grey, OUTPUT / 'grey.png')
        results.append(grey)
        stats_grey = step('brightness stats', stats.brightness_stats, grey)
        if stats_grey is not None:
            print('     ', stats_grey)
        counts = step('histogram', stats.histogram, grey)
        if counts is not None:
            print('      most common grey value:', counts.argmax())
        block = step('brightest block', stats.brightest_block, grey, 32)
        if block is not None:
            print('      brightest 32 x 32 block (row, column):', block)
        mask = step('threshold', masks.threshold, grey, 200)
        if mask is not None:
            box = step('bounding box of the bright pixels', masks.bounding_box, mask)
            print('      ', box)

    means = step('channel means', stats.channel_means, photo)
    if means is not None:
        print('      ', means)

    sheet = step('contact sheet', pipeline.contact_sheet, results, 4)
    if sheet is not None:
        save(sheet, OUTPUT / 'contact_sheet.png')

    print('All steps ran.' if not skipped else f'{len(skipped)} steps skipped.')


if __name__ == '__main__':
    main()
