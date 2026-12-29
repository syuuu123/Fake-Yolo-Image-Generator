# Compare Filters: design

Status: built 2026-12-29

Update, same day: the app was redesigned. Compare Filters is now the **Find a
filter** tab instead of a separate window, Pipeline is now **Layers**, and layers
are kept when another photo is opened. The sketches below show the first layout;
the behaviour is otherwise the same.

## Why

A model can struggle to pick up the region of interest in a raw photo. This
adds a screen that shows one photo under many filters, so the user can pick the
most suitable filter, or mix of filters, and keep the result with its exact
settings.

## What the user asked for

- See different filtering methods applied to a single image.
- Pick the most suitable one and apply it to the image.
- Save the exact tuning used in a JSON file.

Everything below is a proposal to meet those three points.

## The window

A **Compare Filters** button in the main window opens a separate window.

```
[Load Image] [Use Background]            [Save Selected]
+----------+----------+----------+----------+----------+
| Original | CLAHE    | Equalize | Gamma +  | Gamma -  |
+----------+----------+----------+----------+----------+
| Sharpen  | Denoise  | Bilateral| Grayscale| Green ch.|
+----------+----------+----------+----------+----------+
| Edges    | Threshold| Top-hat  | Black-hat|          |
+----------+----------+----------+----------+----------+
Selected: CLAHE + Sharpen    Strength [----o---]  [Add] [Undo] [Reset]
```

- **Load Image / Use Background:** open a file, or take a copy of the current
  background, including a webcam or screen frame.
- **Click a tile:** select it and show it large beside the original.
- **Strength:** tunes the selected filter. Disabled for filters with nothing to
  tune (Original, Equalize, Grayscale, Green channel).
- **Add:** keep the selected filter and redraw the grid on top of it.
- **Undo / Reset:** drop the last added filter / drop them all.
- **Save Selected:** write the photo and its tuning.

## Pipeline view

The **Pipeline** button lists the added filters as layers that run in order.

```
[Add Layer v]
+-------------------------+--------------+--------------+
| 1. Green channel        | before       | after        |
|    [Up] [Down] [Remove] |              |              |
+-------------------------+--------------+--------------+
| 2. Black-hat            | before       | after        |
|    Strength [---o---]   | (= after 1)  |              |
|    [Up] [Down] [Remove] |              |              |
+-------------------------+--------------+--------------+
```

- **Before** is the photo going into that layer; **After** is what comes out.
- Both come from the full-resolution result, shrunk for display.
- The same filter can be used more than once, each with its own strength.
- **Add** in the grid and **Add Layer** here fill the same list.
- Changing a layer reruns only that layer and the ones after it.

## Saving

Two files with the same base name go in the chosen output folder:

- `photo_clahe_sharpen_<timestamp>.png`: full resolution. PNG, so
  compression doesn't alter the filtered result.
- `photo_clahe_sharpen_<timestamp>.json`: the tuning.

```json
{
  "version": 1,
  "source_image": "photo.jpg",
  "output_image": "photo_clahe_sharpen_2026_12_29_143000.png",
  "image_size": {"width": 1920, "height": 1080},
  "opencv_version": "4.10.0",
  "filters": [
    {"name": "clahe", "params": {"clip_limit": 3.0, "tile_grid": 8}},
    {"name": "sharpen", "params": {"amount": 1.2, "sigma": 1.5}}
  ]
}
```

- `filters` is in the order applied, because order changes the result.
- `params` holds the real values passed to the filter, including fixed ones,
  not slider positions.
- `source_image` is the file name only, or `null` for a webcam or screen frame.
- An untouched original saves with an empty `filters` list.
- The original photo is never overwritten.

## Rules that matter

- **What is seen is what is saved.** Blur-type filters look different on a
  shrunken photo. Grid tiles run on a small copy with pixel sizes scaled to
  match, so they are close previews. The large view and the saved file run the
  same full-resolution code with the values written to the JSON.
- **Labels stay valid.** No filter moves or resizes anything, so existing YOLO
  boxes still line up.
- **Bad input doesn't crash the window.** An unreadable image or a failed save
  shows a message. If either saved file fails, the message says which one.
- **The generator is unchanged** apart from the new button.

## Approaches

1. **Separate module and window (proposed).** Filters are plain functions,
   apart from the window code, so they can be tested without a screen. Costs
   one more file.
2. **Everything in the existing script.** Keeps one file, but mixes two tools
   and its file name, with spaces, is awkward to import in tests.
3. **Notebook or command-line contact sheet.** Least code, but no live tuning
   or picking, and it sits outside the app.

## Not included

- Loading a JSON back into the window.
- Filtering a whole folder.
- Running a YOLO model. The choice is made by eye, and the clearest-looking
  filter isn't always the one a model does best with.

The JSON holds what each of these would need, so they can be added later.

## Left to the builder

Default values, slider ranges, tile size, and how to keep the window responsive
during slow filters such as Denoise. No new libraries. Tests cover each filter's
output size and type, filter order, and that replaying a saved JSON on the
source image reproduces the saved PNG exactly.
