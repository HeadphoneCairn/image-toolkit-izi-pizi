# Image toolkit - NumPy group assignment

A small image-processing toolkit written with NumPy only. Every image is a NumPy array:
`(height, width, 3)` for colour, `(height, width)` for grey, dtype `uint8`.
The full assignment is in the notebook *NumPy group assignment.ipynb* on the course platform.
The group divides the functions itself; write the division in `TEAM.md`.

## Files

| File | Who (example division) | What |
|---|---|---|
| `basics.py` | role A | dtypes, shapes, indexing, slicing |
| `colour.py` | role B | vectorised calculations, clipping, broadcasting |
| `masks.py` | role C | boolean masks, `np.where`, lookup tables |
| `stats.py` | role D | aggregations along axes, `bincount`, `argmax` |
| `pipeline.py` | together | `RECIPES`, `apply_recipe`, `contact_sheet` |
| `image_io.py`, `main.py`, `check.py`, `checks/` | given | do not change |
| `images/` | given | the test images |

## Getting started

```
python -m venv .venv
.venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python check.py                   check all functions (or: python check.py colour)
python main.py                    run the toolkit, results in output/
```

## Rules

- No AI tools: write and debug the code yourselves.
- Only `import numpy as np` in the four role modules (`pipeline.py` may also import the role modules).
- No Python loops (`for`, `while`, comprehensions) in `basics.py`, `colour.py`, `masks.py` and `stats.py`;
  no `np.rot90`.
- Do not change the names, parameters or docstrings of the functions, nor the given files.
- Every change reaches `main` through a pull request that a teammate has reviewed.
