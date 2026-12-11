"""Check your functions (given: do not change this file).

    python check.py              check all modules
    python check.py masks        check one module

For every function: 'ok' when all checks pass, 'X' with the first problem, '--' when it is not implemented yet.
The teacher grades with these checks AND with more, hidden checks of the same kind: passing here is necessary,
not sufficient. Read the docstrings carefully.
"""
import ast
import copy
import importlib
import inspect
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MODULES = ['basics', 'colour', 'masks', 'stats', 'pipeline']
LOOP_FREE = ['basics', 'colour', 'masks', 'stats']        # no Python loops over pixels in these modules
MUST_COPY = {'flip', 'rotate90', 'thumbnail', 'apply_mask', 'green_screen', 'apply_recipe'}


# ---------------------------------------------------------------------------
# Test inputs
# ---------------------------------------------------------------------------

def img(seed, h=5, w=7):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def grey(seed, h=5, w=7):
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def floats(seed, h=4, w=6):
    return np.random.default_rng(seed).uniform(-0.2, 1.2, (h, w, 3))


def box_mask(h, w, top, bottom, left, right):
    mask = np.zeros((h, w), dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask


def green_fg(seed, h=6, w=8):
    """A small green-screen image: noisy green, with a red block and a blue pixel."""
    rng = np.random.default_rng(seed)
    image = np.zeros((h, w, 3), dtype=np.int16) + np.array([0, 255, 0], dtype=np.int16)
    image = image + rng.integers(-40, 41, (h, w, 3))
    image[1:3, 2:5] = (200, 30, 40)
    image[h - 2, w - 2] = (10, 120, 250)
    return np.clip(image, 0, 255).astype(np.uint8)


EXTREMES = np.array([[[0, 10, 250], [255, 128, 3]],
                     [[200, 50, 255], [1, 254, 127]]], dtype=np.uint8)


def add_one(image):
    return image + 1


def scale(image, k):
    return image * k


PUBLIC = {
    'basics': [
        ('to_float', (img(1),), {}),
        ('to_float', (grey(2),), {}),
        ('to_uint8', (floats(3),), {}),
        ('to_grey', (img(4),), {}),
        ('to_grey', (EXTREMES,), {}),
        ('crop', (img(5, 6, 8), 1, 2, 3, 4), {}),
        ('crop', (grey(6), 0, 0, 5, 7), {}),
        ('crop', (img(7), 3, 0, 4, 2), {}),
        ('flip', (img(8), 'horizontal'), {}),
        ('flip', (grey(9), 'vertical'), {}),
        ('flip', (img(10), 'diagonal'), {}),
        ('rotate90', (img(11, 3, 5),), {}),
        ('rotate90', (grey(12, 4, 2),), {}),
        ('thumbnail', (img(13, 7, 9), 3), {}),
        ('thumbnail', (img(14), 0), {}),
        ('side_by_side', (img(15, 4, 3), img(16, 4, 5)), {'gap': 2}),
        ('side_by_side', (grey(17, 3, 3), grey(18, 3, 2)), {}),
        ('side_by_side', (img(19, 4, 3), img(20, 5, 3)), {}),
    ],
    'colour': [
        ('adjust_brightness', (EXTREMES, 50), {}),
        ('adjust_brightness', (img(21), -100), {}),
        ('adjust_brightness', (grey(22), 30), {}),
        ('adjust_contrast', (img(23), 1.5), {}),
        ('adjust_contrast', (EXTREMES, 0.5), {}),
        ('invert', (img(24),), {}),
        ('invert', (grey(25),), {}),
        ('gamma', (img(26), 0.5), {}),
        ('gamma', (img(27), 2.2), {}),
        ('gamma', (img(28), 0), {}),
        ('tint', (img(29), (1.2, 0.9, 0.5)), {}),
        ('tint', (EXTREMES, (2, 1, 0)), {}),
        ('sepia', (img(30),), {}),
        ('sepia', (EXTREMES,), {}),
        ('blend', (img(31), img(32), 0.25), {}),
        ('blend', (img(33), img(34, 5, 6), 0.5), {}),
        ('blend', (img(35), img(36), 1.5), {}),
    ],
    'masks': [
        ('threshold', (grey(40), 128), {}),
        ('threshold', (grey(41), 0), {}),
        ('colour_mask', (img(42), (100, 150, 200), 60), {}),
        ('colour_mask', (EXTREMES, (250, 5, 250), 10), {}),
        ('apply_mask', (img(43), grey(44) > 128, (255, 0, 0)), {}),
        ('apply_mask', (img(45), np.zeros((2, 2), dtype=bool), (0, 0, 0)), {}),
        ('green_screen', (green_fg(60), img(46, 6, 8)), {}),
        ('green_screen', (green_fg(61), img(47, 6, 8)), {'tolerance': 30}),
        ('green_screen', (green_fg(62), img(48)), {}),
        ('bounding_box', (box_mask(6, 8, 1, 3, 2, 6),), {}),
        ('bounding_box', (np.zeros((4, 5), dtype=bool),), {}),
        ('posterize', (img(49), 4), {}),
        ('posterize', (grey(50), 3), {}),
        ('posterize', (img(51), 1), {}),
    ],
    'stats': [
        ('histogram', (grey(52),), {}),
        ('histogram', (np.full((3, 4), 7, dtype=np.uint8),), {}),
        ('channel_means', (img(53),), {}),
        ('brightness_stats', (grey(54),), {}),
        ('brightness_stats', (grey(55, 4, 4),), {}),
        ('auto_contrast', (img(56) // 2 + 60,), {}),
        ('auto_contrast', (grey(57) // 4 + 100,), {}),
        ('difference', (EXTREMES, EXTREMES[::-1]), {}),
        ('difference', (img(58), img(59)), {}),
        ('difference', (img(60), img(61, 5, 6)), {}),
        ('brightest_block', (grey(62, 7, 9), 2), {}),
        ('brightest_block', (grey(63, 6, 6), 3), {}),
        ('brightest_block', (grey(64), 9), {}),
    ],
    'pipeline': [
        ('apply_recipe', (img(70), [(add_one, {}), (scale, {'k': 2})]), {}),
        ('apply_recipe', (img(71), []), {}),
        ('contact_sheet', ([img(72, 3, 4), grey(73, 2, 5), img(74, 4, 2)], 2), {'gap': 1}),
        ('contact_sheet', ([img(75, 2, 2)], 3), {'background': 0}),
        ('contact_sheet', ([], 2), {}),
    ],
}


# ---------------------------------------------------------------------------
# Running and comparing (also used by the teacher's grader)
# ---------------------------------------------------------------------------

def _floats_equal(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        return False
    return (np.allclose(actual, expected, atol=1e-6, rtol=0)
            or (np.allclose(expected, np.round(expected, 2)) and np.allclose(np.round(actual, 2), expected)))


def compare(actual, expected):
    """None if actual matches expected, otherwise a short description of the difference."""
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray):
            return f'expected a NumPy array, got {type(actual).__name__}'
        if actual.shape != expected.shape:
            return f'expected shape {expected.shape}, got {actual.shape}'
        if expected.dtype == bool or expected.dtype == np.uint8:
            if actual.dtype != expected.dtype:
                return f'expected dtype {expected.dtype}, got {actual.dtype}'
            if expected.dtype == bool:
                return None if np.array_equal(actual, expected) else 'wrong values'
            largest = np.abs(actual.astype(int) - expected).max() if actual.size else 0
            return None if largest <= 1 else 'wrong values'
        if expected.dtype.kind in 'iu':
            if actual.dtype.kind not in 'iu':
                return f'expected integers, got dtype {actual.dtype}'
            return None if np.array_equal(actual, expected) else 'wrong values'
        return None if _floats_equal(actual, expected) else 'wrong values'
    if expected is None:
        return None if actual is None else f'expected None, got {actual!r}'
    if isinstance(expected, tuple):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            return f'expected a tuple of {len(expected)} values, got {actual!r}'
        return None if all(int(a) == e for a, e in zip(actual, expected)) else f'expected {expected}, got {actual}'
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return f'expected a dictionary with the keys {sorted(expected)}'
        wrong = [key for key in expected if not _floats_equal(actual[key], expected[key])]
        return None if not wrong else f'wrong values for {wrong}'
    if isinstance(expected, float):
        if isinstance(actual, (bool, np.ndarray)) or not np.isscalar(actual):
            return f'expected a number, got {actual!r}'
        return None if _floats_equal(actual, expected) else 'wrong value'
    return None if actual == expected else f'expected {expected!r}, got {actual!r}'


def run_case(function, args, kwargs, expected, must_copy=False):
    """Run one case. Returns None (passed), 'not implemented', or a description of the problem."""
    before = copy.deepcopy(args)
    try:
        result = function(*args, **kwargs)
    except NotImplementedError:
        return 'not implemented'
    except Exception as error:
        if isinstance(expected, str) and expected == 'ValueError' and isinstance(error, ValueError):
            return None
        return f'{type(error).__name__}: {error}'
    if isinstance(expected, str) and expected == 'ValueError':
        return 'expected a ValueError, but no error was raised'
    for old, new in zip(_arrays(before), _arrays(args)):
        if not np.array_equal(old, new):
            return 'the function changes its input'
    if must_copy and isinstance(result, np.ndarray) and any(np.shares_memory(result, a) for a in _arrays(args)):
        return 'the result is a view of the input: return a copy'
    return compare(result, expected)


def _arrays(value):
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, (list, tuple)):
        return [array for item in value for array in _arrays(item)]
    return []


def functions_with_loops(path):
    """The names of the functions in a module file that contain a for or while loop or a comprehension."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    loops = (ast.For, ast.While, ast.comprehension)
    return [node.name for node in tree.body if isinstance(node, ast.FunctionDef)
            and any(isinstance(child, loops) for child in ast.walk(node))]


def score_module(module, cases, expected):
    """{function name: (passed, total, first problem)} for the cases of one module."""
    results = {}
    for index, (name, args, kwargs) in enumerate(cases):
        function = getattr(module, name, None)
        problem = ('function is missing' if function is None
                   else run_case(function, args, kwargs, expected[index], name in MUST_COPY))
        passed, total, first = results.get(name, (0, 0, None))
        results[name] = (passed + (problem is None), total + 1, first or (problem and f'case {total + 1}: {problem}'))
    return results


def encode(value):
    """Expected results as plain Python data (the pickle files then work with every NumPy version)."""
    if isinstance(value, np.ndarray):
        return ('__ndarray__', value.dtype.str, value.shape, value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return tuple(encode(item) for item in value)
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def decode(value):
    if isinstance(value, tuple) and len(value) == 4 and value[0] == '__ndarray__':
        return np.array(value[3], dtype=value[1]).reshape(value[2])
    if isinstance(value, tuple):
        return tuple(decode(item) for item in value)
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        return {key: decode(item) for key, item in value.items()}
    return value


def main(selected):
    expected_file = HERE / 'checks' / 'expected.pkl'
    if not expected_file.exists():
        sys.exit(f'{expected_file} is missing: download it again from the starter repository.')
    expected = decode(pickle.loads(expected_file.read_bytes()))
    sys.path.insert(0, str(HERE))
    total_ok = total = 0
    for name in selected:
        print(f'\n=== {name}.py ===')
        try:
            module = importlib.import_module(name)
        except Exception as error:
            print(f'X    cannot import {name}.py: {type(error).__name__}: {error}')
            continue
        for function, (passed, count, problem) in score_module(module, PUBLIC[name], expected[name]).items():
            total += 1
            if passed == count:
                total_ok += 1
                print(f'ok   {function}')
            elif problem and problem.endswith('not implemented'):
                print(f'--   {function}: not implemented yet')
            else:
                print(f'X    {function} ({passed}/{count} checks): {problem}')
        if name in LOOP_FREE:
            for function in functions_with_loops(inspect.getsourcefile(module)):
                print(f'!    {function} contains a Python loop: vectorise it (loops cost points)')
    print(f'\n{total_ok} of {total} functions pass all public checks.')


if __name__ == '__main__':
    main(sys.argv[1:] or MODULES)
