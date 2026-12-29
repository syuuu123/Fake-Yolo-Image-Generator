"""The "Find a filter" tab.

Shows one photo under many filters so the most suitable one, or a mix of
several, can be picked and tuned by eye. Saves the filtered photo together with
a .json holding the exact values used, in the order they were applied. The
Layers view lists the filters in order, with a before and after for each.
"""
import datetime
import json
import os
import queue
import threading
from collections import namedtuple
from tkinter import Canvas, StringVar, filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import theme
from theme import Slider, enable

DEFAULT_STRENGTH = 50
# Largest width, height the worker prepares. The window shrinks them to fit.
TILE_SIZE = (320, 240)
LAYER_SIZE = (640, 420)
GRID_COLUMNS = 6
POLL_INTERVAL_MS = 50
MAX_MIX_NAME = 80             # keeps file names within the Windows limit


# ----------------------------------------------------------------------------
# Filters (pure functions: BGR image in, BGR image of the same size out)
# ----------------------------------------------------------------------------
def _odd(value, minimum=3):
    """Nearest odd whole number, for filters that need a centre pixel."""
    return max(minimum, int(value) // 2 * 2 + 1)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _bgr(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _on_lightness(img, func):
    """Apply func to lightness only, so colours don't shift."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = func(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe(img, clip_limit, tile_grid):
    return _on_lightness(img, cv2.createCLAHE(clip_limit, (tile_grid, tile_grid)).apply)


def equalize(img):
    return _on_lightness(img, cv2.equalizeHist)


def gamma(img, gamma):
    """Below 1 brightens the shadows, above 1 darkens them."""
    table = np.round(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return cv2.LUT(img, table)


def sharpen(img, amount, sigma):
    return cv2.addWeighted(img, 1 + amount, cv2.GaussianBlur(img, (0, 0), sigma), -amount, 0)


def denoise(img, h, template_size, search_size):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, _odd(template_size), _odd(search_size))


def bilateral(img, diameter, sigma_color, sigma_space):
    return cv2.bilateralFilter(img, _odd(diameter), sigma_color, sigma_space)


def grayscale(img):
    return _bgr(_gray(img))


def value_groups(img, groups):
    """Merge light and dark values into a few flat groups, keeping the colours.

    Each group takes the average lightness of its own pixels, so black stays
    black and the photo keeps its overall brightness.
    """
    def group(lightness):
        index = np.arange(256) * groups // 256
        counts = np.bincount(lightness.ravel(), minlength=256)
        pixels = np.bincount(index, counts, groups)
        totals = np.bincount(index, counts * np.arange(256), groups)
        averages = np.round(totals / np.maximum(pixels, 1)).astype(np.uint8)
        return averages[index][lightness]

    return _on_lightness(img, group)


def upper_values(img, cutoff):
    """Keep pixels at least as light as cutoff (0-255) and turn the rest black."""
    lightness = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    return np.where((lightness >= cutoff)[:, :, None], img, 0).astype(np.uint8)


def green_channel(img):
    """The green channel as gray. Blood vessels show up most clearly in it."""
    return _bgr(img[:, :, 1])


def edges(img, low, high, sigma):
    return _bgr(cv2.Canny(cv2.GaussianBlur(_gray(img), (0, 0), sigma), low, high))


def threshold(img, block_size, offset):
    return _bgr(cv2.adaptiveThreshold(_gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, _odd(block_size), offset))


def _small_details(img, operation, kernel_size):
    """Keep details smaller than the kernel, stretched to full contrast."""
    size = _odd(kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    detail = cv2.morphologyEx(_gray(img), operation, kernel)
    return _bgr(cv2.normalize(detail, None, 0, 255, cv2.NORM_MINMAX))


def top_hat(img, kernel_size):
    """Light up small bright details."""
    return _small_details(img, cv2.MORPH_TOPHAT, kernel_size)


def black_hat(img, kernel_size):
    """Light up small dark details, such as blood vessels."""
    # Black padding makes a thin black margin part of a large dark area, so it
    # isn't lit up as if it were a small detail
    pad = _odd(kernel_size)
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return _small_details(padded, cv2.MORPH_BLACKHAT, kernel_size)[pad:-pad, pad:-pad].copy()


# params: strength from 0 to 1 -> the values passed to func
# pixel_params: values measured in pixels, shrunk along with small previews
Filter = namedtuple("Filter", "label func params tunable pixel_params", defaults=(True, ()))

FILTERS = {
    "clahe": Filter("CLAHE", clahe,
                    lambda s: {"clip_limit": round(1 + 7 * s, 2), "tile_grid": 8}),
    "equalize": Filter("Equalize", equalize, lambda s: {}, tunable=False),
    "gamma_brighten": Filter("Gamma +", gamma, lambda s: {"gamma": round(1 - 0.8 * s, 3)}),
    "gamma_darken": Filter("Gamma -", gamma, lambda s: {"gamma": round(1 + 2 * s, 3)}),
    "sharpen": Filter("Sharpen", sharpen,
                      lambda s: {"amount": round(4 * s, 2), "sigma": 3.0},
                      pixel_params=("sigma",)),
    "denoise": Filter("Denoise", denoise,
                      lambda s: {"h": round(1 + 18 * s, 2), "template_size": 7, "search_size": 21},
                      pixel_params=("template_size", "search_size")),
    "bilateral": Filter("Bilateral", bilateral,
                        lambda s: {"diameter": 15, "sigma_color": round(10 + 140 * s, 1),
                                   "sigma_space": 7.0},
                        pixel_params=("diameter", "sigma_space")),
    "grayscale": Filter("Grayscale", grayscale, lambda s: {}, tunable=False),
    "green_channel": Filter("Green channel", green_channel, lambda s: {}, tunable=False),
    # More strength means fewer groups
    "value_groups": Filter("Value groups", value_groups, lambda s: {"groups": round(10 - 8 * s)}),
    "upper_values": Filter("Upper values", upper_values, lambda s: {"cutoff": round(255 * s)}),
    # More strength means lower limits, so more edges are found
    "edges": Filter("Edges", edges,
                    lambda s: {"low": round(60 - 55 * s, 1), "high": round(150 - 135 * s, 1),
                               "sigma": 2.0},
                    pixel_params=("sigma",)),
    # More strength means only areas well below their surroundings turn black
    "threshold": Filter("Threshold", threshold,
                        lambda s: {"block_size": 51, "offset": round(12 * s, 1)},
                        pixel_params=("block_size",)),
    "top_hat": Filter("Top-hat", top_hat, lambda s: {"kernel_size": _odd(5 + 76 * s)},
                      pixel_params=("kernel_size",)),
    "black_hat": Filter("Black-hat", black_hat, lambda s: {"kernel_size": _odd(5 + 76 * s)},
                        pixel_params=("kernel_size",)),
}


def make_step(name, strength=DEFAULT_STRENGTH):
    """Turn a filter name and a 0-100 strength into the exact values to use."""
    return {"name": name, "params": FILTERS[name].params(strength / 100)}


def apply_step(img, step, scale=1.0):
    """Run one filter. scale is the size of img relative to the full photo."""
    spec = FILTERS[step["name"]]
    params = dict(step["params"])
    if scale != 1.0:
        for name in spec.pixel_params:
            params[name] = max(0.3, params[name] * scale)
    return spec.func(img, **params)


def apply_steps(img, steps, scale=1.0):
    for step in steps:
        img = apply_step(img, step, scale)
    return img


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------
def read_image(path):
    """Read a BGR image, or return None. cv2.imread fails on non-English paths."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def save_result(folder, source_name, img, steps):
    """Write the filtered photo and its tuning. Returns (png path, json path)."""
    now = datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
    stem = os.path.splitext(source_name)[0] if source_name else "live"
    mix = "_".join(step["name"] for step in steps)[:MAX_MIX_NAME] or "original"
    base = unique = os.path.join(folder, f"{stem}_{mix}_{now}")
    count = 2
    while os.path.exists(unique + ".png") or os.path.exists(unique + ".json"):
        unique = f"{base}_{count}"
        count += 1
    png_path, json_path = unique + ".png", unique + ".json"

    tuning = {
        "version": 1,
        "source_image": source_name,
        "output_image": os.path.basename(png_path),
        "image_size": {"width": img.shape[1], "height": img.shape[0]},
        "opencv_version": cv2.__version__,
        "filters": steps,
    }
    try:
        cv2.imencode(".png", img)[1].tofile(png_path)
    except OSError as error:
        raise OSError(f"The photo could not be saved, so no tuning was written: {error}") from error
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(tuning, f, indent=2, ensure_ascii=False)
    except OSError as error:
        raise OSError(f"The photo was saved, but its tuning file was not: {error}") from error
    return png_path, json_path


# ----------------------------------------------------------------------------
# Tab
# ----------------------------------------------------------------------------
def shrink_to(img, size):
    """Shrink img to fit within size (width, height). Never enlarges."""
    h, w = img.shape[:2]
    scale = min(size[0] / w, size[1] / h, 1)
    if scale == 1:
        return img
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def to_photo(bgr_img, master=None):
    """Convert a BGR OpenCV image into a Tk PhotoImage."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb), master=master)


def describe(step):
    """The exact values of a step, for people to read."""
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in step["params"].items())


# The widgets of one layer in the layers view
LayerRow = namedtuple("LayerRow", "before after after_label values slider")


class FilterTab:
    """get_background() returns (image, file name); get_output_dir() a folder or None."""

    def __init__(self, parent, get_background, get_output_dir):
        self.get_background = get_background
        self.get_output_dir = get_output_dir

        self.image = None             # full-resolution photo
        self.source_name = None       # its file name, None for a live frame
        self.layers = []              # [filter name, strength] pairs added so far
        self.selected = None          # filter being tried, None for the layers as they are
        self.strengths = {}           # strength per filter, kept while browsing
        self.result = None            # full-resolution photo for the current settings

        # Filters run on a worker thread. A result is used only if its ticket
        # is still the newest one, so late results can't replace newer ones.
        self._jobs = queue.Queue()
        self._done = queue.Queue()
        self._ticket = 0
        self._slider_job = None
        self._resize_job = None
        self._photos = {}             # keeps PhotoImages alive (Tk does not)
        self._sources = {}            # widget -> (image, box), to refit on resize

        self.frame = ttk.Frame(parent)
        self._build_widgets()
        self._refresh()

        threading.Thread(target=self._work, daemon=True).start()
        self._poll_job = self.frame.after(POLL_INTERVAL_MS, self._poll)

    # --- layout -------------------------------------------------------------
    def _build_widgets(self):
        top = ttk.Frame(self.frame, padding=(12, 8))
        top.pack(fill="x")
        ttk.Button(top, text="Open photo", command=self.load_image).pack(side="left")
        ttk.Button(top, text="Use background", command=self.use_background).pack(
            side="left", padx=(8, 24))
        self.view_choice = StringVar(self.frame, "grid")
        self.grid_button = ttk.Radiobutton(
            top, text="All filters", style="View.Toolbutton", value="grid",
            variable=self.view_choice, command=self.show_grid)
        self.grid_button.pack(side="left")
        self.pipeline_button = ttk.Radiobutton(
            top, style="View.Toolbutton", value="layers",
            variable=self.view_choice, command=self.show_pipeline)
        self.pipeline_button.pack(side="left", padx=4)
        self.save_button = ttk.Button(top, text="Save photo and tuning", style="Primary.TButton",
                                      command=self.save)
        self.save_button.pack(side="right")

        bottom = ttk.Frame(self.frame, padding=(12, 8))
        bottom.pack(side="bottom", fill="x")
        self.reset_button = ttk.Button(bottom, text="Remove all layers", command=self.reset)
        self.reset_button.pack(side="right")
        self.undo_button = ttk.Button(bottom, text="Undo last layer", command=self.undo)
        self.undo_button.pack(side="right", padx=8)
        self.status = ttk.Label(bottom)
        self.status.pack(side="left", fill="x", expand=True)

        self.body = ttk.Frame(self.frame, style="Stage.TFrame")
        self.body.pack(fill="both", expand=True)
        self.body.pack_propagate(False)
        self.body.bind("<Configure>", self._on_resize)
        self._build_empty_view()
        self._build_grid_view()
        self._build_large_view()
        self._build_pipeline_view()
        self._show_view(self.empty_view)

    def _view(self, padding=0):
        return ttk.Frame(self.body, style="Stage.TFrame", padding=padding)

    def _build_empty_view(self):
        self.empty_view = self._view()
        middle = ttk.Frame(self.empty_view, style="Stage.TFrame")
        middle.place(relx=0.5, rely=0.45, anchor="center")
        ttk.Label(middle, text="See one photo under every filter",
                  style="StageTitle.TLabel").pack()
        ttk.Label(middle, text="Pick the one that makes your target stand out, tune it, "
                               "and stack more on top.",
                  style="StageMuted.TLabel").pack(pady=(6, 16))
        ttk.Button(middle, text="Open photo", style="Primary.TButton",
                   command=self.load_image).pack()

    def _build_grid_view(self):
        self.grid_view = self._view(padding=8)
        self.tiles = {}
        names = [None, *FILTERS]
        for i, name in enumerate(names):
            tile = ttk.Button(self.grid_view, compound="top", style="Tile.TButton",
                              command=lambda name=name: self.select(name))
            tile.grid(row=i // GRID_COLUMNS, column=i % GRID_COLUMNS, padx=3, pady=3)
            self.tiles[name] = tile
        self.grid_rows = -(-len(names) // GRID_COLUMNS)
        for column in range(GRID_COLUMNS):
            self.grid_view.columnconfigure(column, weight=1, uniform="tile")
        for row in range(self.grid_rows):
            self.grid_view.rowconfigure(row, weight=1, uniform="tile")

    def _build_large_view(self):
        self.large_view = self._view(padding=12)
        controls = ttk.Frame(self.large_view, style="Stage.TFrame")
        controls.pack(side="bottom", fill="x", pady=(12, 0))
        ttk.Button(controls, text="Back to all filters", command=self.show_grid).pack(side="left")
        self.add_button = ttk.Button(controls, text="Add as a layer", command=self.add)
        self.add_button.pack(side="right")
        self.slider = Slider(controls, "Strength", 0, 100, DEFAULT_STRENGTH, self._on_slider,
                             stage=True)
        self.slider.pack(side="left", fill="x", expand=True, padx=40)

        def picture():
            side = ttk.Frame(self.large_view, style="Stage.TFrame")
            side.pack(side="left", fill="both", expand=True)
            label = ttk.Label(side, text="Original", style="StageHeading.TLabel")
            label.pack(pady=(0, 8))
            image = ttk.Label(side, style="Stage.TLabel")
            image.pack()
            return label, image

        _label, self.large_original = picture()
        self.large_result_label, self.large_result = picture()

    def _build_pipeline_view(self):
        self.pipeline_view = self._view()
        header = ttk.Frame(self.pipeline_view, style="Stage.TFrame", padding=(12, 10))
        header.pack(fill="x")
        self.add_layer_button = ttk.Menubutton(header, text="Add layer")
        self.layer_menu = theme.menu(self.add_layer_button)
        for name, spec in FILTERS.items():
            self.layer_menu.add_command(label=spec.label,
                                        command=lambda name=name: self.add_layer(name))
        self.add_layer_button.config(menu=self.layer_menu)
        self.add_layer_button.pack(side="left")
        self.pipeline_hint = ttk.Label(header, style="StageMuted.TLabel")
        self.pipeline_hint.pack(side="left", padx=12)

        self.scroller = Canvas(self.pipeline_view, highlightthickness=0, bg=theme.STAGE)
        bar = ttk.Scrollbar(self.pipeline_view, command=self.scroller.yview)
        self.scroller.config(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.scroller.pack(side="left", fill="both", expand=True)
        self.rows_frame = ttk.Frame(self.scroller, style="Stage.TFrame")
        rows_item = self.scroller.create_window(0, 0, anchor="nw", window=self.rows_frame)
        self.scroller.bind("<Configure>", lambda event: self.scroller.itemconfig(
            rows_item, width=event.width))
        self.rows_frame.bind("<Configure>", lambda _event: self.scroller.config(
            scrollregion=self.scroller.bbox("all")))
        self.frame.winfo_toplevel().bind("<MouseWheel>", self._on_wheel, add="+")
        self.rows = []

    def _build_rows(self):
        """One row per layer. Rebuilt when layers change, not while tuning them."""
        for row in self.rows:
            for widget in (row.before, row.after):
                self._photos.pop(widget, None)
                self._sources.pop(widget, None)
        for child in self.rows_frame.winfo_children():
            child.destroy()
        self.rows = []
        for i, (name, strength) in enumerate(self.layers):
            spec = FILTERS[name]
            frame = ttk.Frame(self.rows_frame, padding=12)
            frame.pack(fill="x", padx=12, pady=(0, 10))
            controls = ttk.Frame(frame, width=300)
            controls.pack(side="left", fill="y", padx=(0, 16))
            controls.pack_propagate(False)
            ttk.Label(controls, text=f"{i + 1}. {spec.label}",
                      style="Heading.TLabel").pack(anchor="w")
            values = ttk.Label(controls, style="Muted.TLabel", wraplength=290)
            values.pack(anchor="w", pady=(2, 10))
            slider = None
            if spec.tunable:
                slider = Slider(controls, "Strength", 0, 100, strength,
                                lambda value, i=i: self._on_layer_slider(i, value))
                slider.pack(fill="x", pady=(0, 10))
            buttons = ttk.Frame(controls)
            buttons.pack(anchor="w")
            up = ttk.Button(buttons, text="Up", width=5, command=lambda i=i: self.move_layer(i, -1))
            down = ttk.Button(buttons, text="Down", width=6,
                              command=lambda i=i: self.move_layer(i, 1))
            remove = ttk.Button(buttons, text="Remove", command=lambda i=i: self.remove_layer(i))
            for button in (up, down, remove):
                button.pack(side="left", padx=(0, 6))
            enable(up, i > 0)
            enable(down, i < len(self.layers) - 1)

            pictures = []
            for text in ("Before", "After"):
                side = ttk.Frame(frame)
                side.pack(side="left", fill="both", expand=True)
                label = ttk.Label(side, text=text, style="Muted.TLabel")
                label.pack(pady=(0, 4))
                picture = ttk.Label(side)
                picture.pack()
                pictures.append((picture, label))
            (before, _), (after, after_label) = pictures
            self.rows.append(LayerRow(before, after, after_label, values, slider))
            self._show_values(i)
        if self.rows:
            self._place(self.rows[0].before, self.image, self._layer_box)

    def _show_values(self, i):
        self.rows[i].values.config(text=describe(self.steps[i]) or "Nothing to tune")

    def _on_wheel(self, event):
        if (self.view is self.pipeline_view and self.scroller.winfo_ismapped()
                and self.scroller.yview() != (0.0, 1.0)):
            self.scroller.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _show_view(self, view):
        for other in (self.empty_view, self.grid_view, self.large_view, self.pipeline_view):
            other.pack_forget()
        view.pack(fill="both", expand=True)
        self.view = view
        self.view_choice.set("layers" if view is self.pipeline_view else "grid")

    # --- pictures -----------------------------------------------------------
    # Room for each kind of picture at the current window size
    def _tile_box(self):
        return (max(120, self.body.winfo_width() // GRID_COLUMNS - 32),
                max(90, self.body.winfo_height() // self.grid_rows - 60))

    def _large_box(self):
        return (max(240, self.body.winfo_width() // 2 - 24),
                max(180, self.body.winfo_height() - 130))

    def _layer_box(self):
        return max(160, (self.body.winfo_width() - 420) // 2), 320

    def _place(self, widget, img, box):
        """Show img at whatever size fits now, and refit it on resize."""
        self._sources[widget] = (img, box)
        self._show(widget, shrink_to(img, box()))

    def _show(self, widget, img):
        photo = to_photo(img, self.frame)
        widget.config(image=photo)
        self._photos[widget] = photo

    def _on_resize(self, _event):
        if self._resize_job is not None:
            self.frame.after_cancel(self._resize_job)
        self._resize_job = self.frame.after(100, self._refit)

    def _refit(self):
        self._resize_job = None
        for widget, (img, box) in self._sources.items():
            self._show(widget, shrink_to(img, box()))

    # --- current settings ---------------------------------------------------
    @property
    def steps(self):
        return [make_step(name, strength) for name, strength in self.layers]

    def current_steps(self):
        if self.selected is None:
            return list(self.steps)
        return self.steps + [self._step(self.selected)]

    def _step(self, name):
        return make_step(name, self.strengths.get(name, DEFAULT_STRENGTH))

    def _refresh(self):
        """Match labels and buttons to the current settings."""
        loaded = self.image is not None
        mix = " + ".join(FILTERS[s["name"]].label for s in self.current_steps())
        if not loaded:
            text = ""
        elif self.result is None:
            text = f"Working on {mix or 'the original'}..."
        else:
            text = f"Showing {mix or 'the original'}"
            if self.selected is not None:
                values = describe(self._step(self.selected))
                text += f" ({values})" if values else ""
        self.status.config(text=text)
        self.large_result_label.config(text=mix or "Original")
        self.pipeline_button.config(
            text=f"Layers ({len(self.layers)})" if self.layers else "Layers")
        self.pipeline_hint.config(
            text="Each layer works on the result of the one above it." if self.layers
            else "No layers yet. Add one to start.")

        enable(self.save_button, loaded and self.result is not None)
        enable(self.add_button, self.selected is not None)
        enable(self.grid_button, loaded)
        enable(self.pipeline_button, loaded)
        enable(self.undo_button, bool(self.layers))
        enable(self.reset_button, bool(self.layers))
        self.slider.enable(self.selected is not None and FILTERS[self.selected].tunable)
        for name, tile in self.tiles.items():
            if name is None:
                label = "With your layers" if self.layers else "Original"
            else:
                label = FILTERS[name].label
            tile.config(text=label, style="SelectedTile.TButton" if name == self.selected
                        else "Tile.TButton")

    def _set_slider(self):
        """Show the selected filter's strength without triggering a redraw."""
        self.slider.set(self.strengths.get(self.selected, DEFAULT_STRENGTH), notify=False)

    # --- worker -------------------------------------------------------------
    def _request(self, grid=False):
        """Recompute the full-resolution result, and the grid too if asked."""
        if self._slider_job is not None:
            self.frame.after_cancel(self._slider_job)
            self._slider_job = None
        self._ticket += 1
        self.result = None
        tiles = [(name, self.steps + ([self._step(name)] if name else []))
                 for name in self.tiles] if grid else []
        layers = self.view is self.pipeline_view
        if layers:
            for row in self.rows:
                row.after_label.config(text="After (working...)")
        self._jobs.put((self._ticket, self.image, self.current_steps(), tiles, layers))
        self._refresh()

    def _work(self):
        # The last full run: outputs[i] is the photo after the first i steps.
        # Reused so that changing one layer doesn't repeat the ones before it.
        cached_image, cached, outputs = None, [], []
        while True:
            job = self._jobs.get()
            if job is None:
                return
            ticket, image, steps, tiles, layers = job
            try:
                if tiles:
                    small = shrink_to(image, TILE_SIZE)
                    scale = small.shape[1] / image.shape[1]
                    for name, tile_steps in tiles:
                        # Tiles stay valid when only the selection moved on, so
                        # they are always drawn; a newer grid job redraws them.
                        self._done.put(("tile", image, tile_steps, name,
                                        apply_steps(small, tile_steps, scale)))
                if ticket != self._ticket:
                    continue
                # Keep the outputs up to the first layer that changed
                same = 0
                if cached_image is image:
                    while same < min(len(steps), len(outputs) - 1) and steps[same] == cached[same]:
                        same += 1
                else:
                    outputs = [image]
                cached_image, cached, outputs = image, steps, outputs[:same + 1]
                for i, step in enumerate(steps):
                    if i >= same:
                        if ticket != self._ticket:
                            break
                        outputs.append(apply_step(outputs[-1], step))
                    if layers:
                        self._done.put(("layer", ticket, i, shrink_to(outputs[i + 1], LAYER_SIZE)))
                else:
                    self._done.put(("result", ticket, outputs[-1]))
            except (cv2.error, MemoryError) as error:
                self._done.put(("error", ticket, error))

    def _poll(self):
        self._poll_job = self.frame.after(POLL_INTERVAL_MS, self._poll)
        while True:
            try:
                kind, *data = self._done.get_nowait()
            except queue.Empty:
                return
            if kind == "tile":
                image, steps, name, img = data
                if image is self.image and steps[:len(steps) - (name is not None)] == self.steps:
                    self._place(self.tiles[name], img, self._tile_box)
            elif data[0] == self._ticket:
                if kind == "error":
                    self.status.config(text="This filter could not be applied.")
                    messagebox.showerror("Filter failed", str(data[1]), parent=self.frame)
                elif kind == "layer":
                    _, i, img = data
                    self._place(self.rows[i].after, img, self._layer_box)
                    self.rows[i].after_label.config(text="After")
                    if i + 1 < len(self.rows):
                        self._place(self.rows[i + 1].before, img, self._layer_box)
                else:
                    self.result = data[1]
                    self._place(self.large_result, self.result, self._large_box)
                    self._refresh()

    # --- actions ------------------------------------------------------------
    def load_image(self):
        path = filedialog.askopenfilename(parent=self.frame)
        if not path:
            return
        img = read_image(path)
        if img is None:
            messagebox.showerror("Can't open photo", f"This file isn't a readable image:\n{path}",
                                 parent=self.frame)
            return
        self.set_image(img, os.path.basename(path))

    def use_background(self):
        img, name = self.get_background()
        if img is None:
            messagebox.showinfo("No background yet",
                                "Open a background in the Create images tab first.",
                                parent=self.frame)
            return
        self.set_image(img.copy(), name)

    def set_image(self, img, name):
        """Start on a new photo. Layers are kept, so a mix can be tried on several."""
        self.image, self.source_name = img, name
        self._place(self.large_original, img, self._large_box)
        if self.view is self.empty_view:
            self._show_view(self.grid_view)
        self._change_layers(self.layers)

    def select(self, name):
        self.selected = name
        self._set_slider()
        self._place(self.large_result, self.image, self._large_box)
        self._show_view(self.large_view)
        self._request()

    def show_grid(self):
        self._show_view(self.grid_view)
        self._request(grid=True)      # the tuned tile picks up its new strength

    def show_pipeline(self):
        self.selected = None
        self._show_view(self.pipeline_view)
        self._build_rows()
        self._request()

    def add_layer(self, name):
        self._change_layers(self.layers + [[name, DEFAULT_STRENGTH]])
        self.frame.update_idletasks()
        self.scroller.yview_moveto(1)     # bring the new layer into view

    def move_layer(self, i, by):
        layers = list(self.layers)
        layers.insert(i + by, layers.pop(i))
        self._change_layers(layers)

    def remove_layer(self, i):
        self._change_layers(self.layers[:i] + self.layers[i + 1:])

    def _on_layer_slider(self, i, value):
        self.layers[i][1] = value
        self._show_values(i)
        self._recompute_soon()

    def _on_slider(self, value):
        self.strengths[self.selected] = value
        self._recompute_soon()

    def _recompute_soon(self):
        """Wait for the slider to settle before running any filters."""
        self.result = None            # nothing stale can be saved while dragging
        self._ticket += 1
        self._refresh()
        if self._slider_job is not None:
            self.frame.after_cancel(self._slider_job)
        self._slider_job = self.frame.after(150, self._request)

    def _change_layers(self, layers):
        self.layers = layers
        self.selected = None
        self.strengths = {}
        if self.view is self.pipeline_view:
            self._build_rows()
            self._request()
        else:
            self._show_view(self.grid_view)
            self._request(grid=True)

    def add(self):
        strength = self.strengths.get(self.selected, DEFAULT_STRENGTH)
        self._change_layers(self.layers + [[self.selected, strength]])

    def undo(self):
        self._change_layers(self.layers[:-1])

    def reset(self):
        self._change_layers([])

    def save(self):
        # Taken first: the folder dialog lets other events run
        result, steps, name = self.result, self.current_steps(), self.source_name
        folder = self.get_output_dir()
        if not folder:
            return
        try:
            png_path, _json_path = save_result(folder, name, result, steps)
        except OSError as error:
            messagebox.showerror("Not saved", str(error), parent=self.frame)
            return
        self.status.config(text=f"Saved {os.path.basename(png_path)} and its .json in {folder}")

    def close(self):
        self._ticket += 1
        self._jobs.put(None)
        for job in (self._poll_job, self._slider_job, self._resize_job):
            if job is not None:
                self.frame.after_cancel(job)
        self.frame.destroy()
