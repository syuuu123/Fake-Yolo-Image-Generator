# Compare Filters Implementation Plan

**Goal:** A window that shows one photo under many filters, lets the user mix and tune them, and saves the photo plus its exact tuning as JSON.

**Architecture:** `filter_compare.py` holds the filters as plain functions, the save code, and the Tk window. A worker thread runs the filters so slow ones don't freeze the window. The main script only gains a button.

**Tech Stack:** Tk, OpenCV, NumPy, Pillow (all already required); tests use `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-29-compare-filters-design.md`

## Review Focus

- Photo path with non-English characters: loads and saves.
- Very small photo (a few pixels): every filter still runs.
- Saving twice in one second: the second save doesn't overwrite the first.
- JSON write fails after the photo is written: the message says which file is missing.
- Moving the slider while a slow filter runs: only the newest result is shown or saved.

### Task 1: Filters and saving

Files: `filter_compare.py`, `tests/test_filter_compare.py`

- `make_step(name, strength) -> {"name", "params"}`: strength 0-100 becomes real, rounded values
- `apply_step(img, step, scale=1.0)`, `apply_steps(img, steps, scale=1.0)`: `scale` shrinks pixel-sized values for tiles
- `read_image(path)`, `save_result(folder, source_name, img, steps) -> (png_path, json_path)`

- [x] Tests: output size and type, order matters, input unchanged, JSON replay equals the PNG, plus the first four Review Focus lines
- [x] Implement

### Task 2: Window and button

Files: `filter_compare.py`, `Fake Image Generator GUI_v2.py`, `README.md`

- `CompareFiltersWindow(parent, get_background, get_output_dir)`; `get_background() -> (img or None, name or None)`
- Grid view; clicking a tile swaps to the large original/filtered view, with a button back to the grid
- Save is disabled until the full-resolution result for the current settings is ready

- [x] Implement, then drive the real window with Glaucoma49.jpg: grid, tune, add, undo, save, replay the JSON
