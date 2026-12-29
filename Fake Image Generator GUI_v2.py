"""Fake YOLO image generator.

Create images: open a background (image file, webcam or screen) and a subject,
then click the background to paste the subject there. Save the result as a .jpg
together with a YOLO annotation .txt (class 0).

Find a filter: see filter_compare.py.
"""
import datetime
import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pyautogui
from scipy import ndimage

import theme
from filter_compare import FilterTab, read_image, shrink_to, to_photo
from theme import Slider, enable

MAX_DISPLAY_DIM = 1000        # live frames with a longer side are shrunk to this
BBOX_PADDING_PX = 3           # extra pixels added to the YOLO box size
WEBCAM_INTERVAL_MS = 30
SCREENGRAB_INTERVAL_MS = 1000
SUBJECT_PREVIEW = (320, 150)  # largest width, height


# ----------------------------------------------------------------------------
# Image helpers (pure functions, BGR images throughout)
# ----------------------------------------------------------------------------
def fit_to_frame(img, max_dim=MAX_DISPLAY_DIM):
    """Shrink img so its longest side is at most max_dim, keeping aspect ratio."""
    h, w = img.shape[:2]
    scale = max(h, w) / max_dim
    if scale >= 1:
        img = cv2.resize(img, (int(w / scale), int(h / scale)))
    return img


def size_to_scale(size_val):
    """Map the size slider value to a scale factor.

    Negative n -> 1/|n| (shrink), 0 -> 1 (unchanged), positive n -> n (enlarge).
    """
    if size_val < 0:
        return 1 / -size_val
    return size_val or 1


def extract_subject(img):
    """Separate the subject from a plain background using adaptive thresholding.

    Returns (subject with background pixels zeroed, binary mask).
    """
    gray = cv2.blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3))
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 15, -2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 1), np.uint8))
    # Fill each outer contour so the subject's interior is fully included
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(img, img, mask=mask), mask


def paste_subject(background, subject, mask, x_n, y_n):
    """Paste the masked subject centred at normalised (x_n, y_n), in place.

    Parts of the subject that fall outside the background are clipped.
    Returns the pasted region (x0, y0, x1, y1), or None if nothing overlaps.
    """
    bg_h, bg_w = background.shape[:2]
    sub_h, sub_w = subject.shape[:2]

    # Subject's top-left corner in background coordinates (may be negative)
    left = int(bg_w * x_n) - sub_w // 2
    top = int(bg_h * y_n) - sub_h // 2

    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + sub_w, bg_w), min(top + sub_h, bg_h)
    if x1 <= x0 or y1 <= y0:
        return None

    sub_crop = subject[y0 - top:y1 - top, x0 - left:x1 - left]
    on_subject = mask[y0 - top:y1 - top, x0 - left:x1 - left] > 0
    background[y0:y1, x0:x1][on_subject] = sub_crop[on_subject]
    return x0, y0, x1, y1


def yolo_bbox(region, img_w, img_h, padding=BBOX_PADDING_PX):
    """Convert a pixel region (x0, y0, x1, y1) to normalised YOLO (xc, yc, w, h)."""
    x0, y0, x1, y1 = region
    x_center = (x0 + x1) / 2 / img_w
    y_center = (y0 + y1) / 2 / img_h
    width = min(x1 - x0 + padding, img_w) / img_w
    height = min(y1 - y0 + padding, img_h) / img_h
    return x_center, y_center, width, height


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
def describe_size(size_val):
    """The size slider's value as people would say it."""
    if size_val < -1:
        return f"1/{-size_val}"
    return f"{size_to_scale(size_val):g}x"


class FakeImageGenerator:
    def __init__(self, root):
        self.root = root
        root.title("Fake YOLO Image Generator")
        width = min(1500, root.winfo_screenwidth() - 80)
        height = min(940, root.winfo_screenheight() - 120)
        root.geometry(f"{width}x{height}")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        theme.apply_theme(root)
        theme.dark_title_bar(root)

        self.background = None        # BGR background image
        self.background_name = None   # its file name, None for a live frame
        self.subject_original = None  # BGR subject image as loaded
        self.subject = None           # subject after size/rotation/brightness edits
        self.pending = None           # (composite, region) waiting for Save or Discard
        self.output_dir = None

        self.live_mode = None         # None, "webcam" or "screengrab"
        self.capture = None           # cv2.VideoCapture while webcam is on
        self._live_job = None         # pending root.after() id of the live loop
        self._subject_job = None      # pending subject redraw after a slider moves
        self._photos = {}             # keeps PhotoImages alive (Tk does not)
        self._stage_rect = None       # where the photo is drawn: x, y, width, height

        self._build_widgets()
        self._refresh()

    # --- layout -------------------------------------------------------------
    def _build_widgets(self):
        tabs = ttk.Frame(self.root, padding=(12, 8, 12, 0))
        tabs.pack(fill="x")
        self.tab = tk.StringVar(self.root, "create")
        for value, text in (("create", "Create images"), ("filter", "Find a filter")):
            ttk.Radiobutton(tabs, text=text, value=value, variable=self.tab,
                            style="Tab.Toolbutton", command=self.show_tab).pack(side="left")

        self.create_tab = ttk.Frame(self.root)
        self.filter_tab = FilterTab(self.root, lambda: (self.background, self.background_name),
                                    self._ask_output_dir_once)
        self._build_steps()
        self._build_stage()
        self.show_tab()

        self.root.bind("s", self._on_save_key)
        self.root.bind("S", self._on_save_key)
        self.root.bind("<Escape>", lambda _event: self.discard())

    def show_tab(self):
        create = self.tab.get() == "create"
        (self.filter_tab.frame if create else self.create_tab).pack_forget()
        (self.create_tab if create else self.filter_tab.frame).pack(fill="both", expand=True)

    def _build_steps(self):
        """The panel on the right: the three things to set up, in order."""
        panel = ttk.Frame(self.create_tab, padding=16, width=390)
        panel.pack(side="right", fill="y")
        def step(text, first=False):
            ttk.Label(panel, text=text, style="Heading.TLabel").pack(
                anchor="w", pady=(0 if first else 22, 8))

        def row():
            frame = ttk.Frame(panel)
            frame.pack(fill="x", pady=(0, 6))
            return frame

        step("1. Background", first=True)
        buttons = row()
        ttk.Button(buttons, text="Open photo", command=self.load_background).pack(side="left")
        self.live_buttons = {}
        for mode in ("webcam", "screengrab"):
            button = ttk.Button(buttons, command=lambda mode=mode: self.toggle_live_feed(mode))
            button.pack(side="left", padx=(8, 0))
            self.live_buttons[mode] = button

        step("2. Subject")
        ttk.Button(row(), text="Open subject", command=self.load_subject).pack(side="left")
        holder = tk.Frame(panel, bg=theme.STAGE, height=SUBJECT_PREVIEW[1] + 12)
        holder.pack(fill="x", pady=(2, 10))
        holder.pack_propagate(False)
        self.subject_view = ttk.Label(holder, style="StageMuted.TLabel", anchor="center",
                                      text="Use a photo with a plain background")
        self.subject_view.pack(fill="both", expand=True)

        def slider(label, low, high, value, show=str):
            made = Slider(panel, label, low, high, value, self._on_subject_slider, show)
            made.pack(fill="x", pady=3)
            return made

        self.size_slider = slider("Size", -20, 2, -1, describe_size)
        self.rotation_slider = slider("Rotation", 0, 360, 0, lambda v: f"{v}\u00b0")
        self.contrast_slider = slider("Contrast", 10, 30, 10, lambda v: f"{v / 10:g}x")
        self.brightness_slider = slider("Brightness", -127, 127, 0, lambda v: f"{v:+d}" if v else "0")
        self.random_size_slider = slider("Vary size", 0, 3, 0, lambda v: f"\u00b1{v}" if v else "Off")
        self.random_angle = tk.BooleanVar(self.root, False)
        ttk.Checkbutton(panel, text="Rotate randomly on each paste", variable=self.random_angle,
                        command=self._on_subject_slider).pack(anchor="w", pady=(6, 0))

        step("3. Save to")
        ttk.Button(row(), text="Choose folder", command=self.set_output_dir).pack(side="left")
        self.folder_label = ttk.Label(panel, style="Muted.TLabel", wraplength=350)
        self.folder_label.pack(anchor="w")

        # Never let the window get too short to show every step
        panel.update_idletasks()
        needed = panel.winfo_reqheight() + 120
        panel.pack_propagate(False)
        self.root.minsize(1000, min(needed, self.root.winfo_screenheight() - 120))

    def _build_stage(self):
        """The photo area, with what to do next written underneath."""
        bar = ttk.Frame(self.create_tab, padding=(12, 8))
        bar.pack(side="bottom", fill="x")
        self.discard_button = ttk.Button(bar, text="Discard (Esc)", command=self.discard)
        self.discard_button.pack(side="right")
        self.save_button = ttk.Button(bar, text="Save image (S)", style="Primary.TButton",
                                      command=self.save_pending)
        self.save_button.pack(side="right", padx=8)
        self.status = ttk.Label(bar)
        self.status.pack(side="left", fill="x", expand=True)

        self.stage = tk.Canvas(self.create_tab, bg=theme.STAGE, highlightthickness=0)
        self.stage.pack(fill="both", expand=True)
        self.stage.bind("<Configure>", lambda _event: self._draw_stage())
        self.stage.bind("<Motion>", self._on_mouse_move)
        self.stage.bind("<Leave>", lambda _event: self.stage.delete("outline"))
        self.stage.bind("<ButtonPress-1>", self.on_click)

    # --- drawing ------------------------------------------------------------
    def _draw_stage(self):
        """Draw the pasted result if there is one, otherwise the background."""
        width, height = self.stage.winfo_width(), self.stage.winfo_height()
        self.stage.delete("all")
        self._stage_rect = None
        img = self.pending[0] if self.pending else self.background
        if img is None:
            self.stage.create_text(width / 2, height * 0.45, text="Open a background to start",
                                   fill=theme.TEXT, font=theme.TITLE)
            self.stage.create_text(width / 2, height * 0.45 + 40, fill=theme.MUTED, font=theme.BODY,
                                   text="Then open a subject and click where it should go.")
            return
        shown = shrink_to(img, (max(1, width - 24), max(1, height - 24)))
        h, w = shown.shape[:2]
        x, y = (width - w) // 2, (height - h) // 2
        self._stage_rect = (x, y, w, h)
        self._photos["stage"] = to_photo(shown, self.root)
        self.stage.create_image(x, y, anchor="nw", image=self._photos["stage"])
        if self.pending:
            img_h, img_w = img.shape[:2]
            self._draw_box("box", *yolo_bbox(self.pending[1], img_w, img_h), width=2)

    def _draw_box(self, tag, x_n, y_n, w_n, h_n, **options):
        """Draw a normalised, centred box over the photo."""
        x, y, w, h = self._stage_rect
        self.stage.create_rectangle(x + (x_n - w_n / 2) * w, y + (y_n - h_n / 2) * h,
                                    x + (x_n + w_n / 2) * w, y + (y_n + h_n / 2) * h,
                                    outline=theme.ACCENT, tags=tag, **options)

    def _refresh(self, message=None):
        """Match buttons and the line under the photo to what can be done now."""
        if message is None:
            if self.pending:
                message = "Keep this one? Click somewhere else to try another spot."
            elif self.background is None:
                message = ""
            elif self.subject_original is None:
                message = "Now open a subject to paste."
            else:
                message = "Click the photo to paste the subject there."
        self.status.config(text=message)
        enable(self.save_button, self.pending is not None)
        enable(self.discard_button, self.pending is not None)
        for mode, name in (("webcam", "Webcam"), ("screengrab", "Screen")):
            self.live_buttons[mode].config(text="Freeze" if self.live_mode == mode else name)
        self.folder_label.config(text=self.output_dir or "You'll be asked when you first save.")
        self.stage.config(cursor="tcross" if self.background is not None
                          and self.subject_original is not None else "")

    # --- loading ------------------------------------------------------------
    def _ask_image(self):
        """Returns (image, file name), or (None, None) if nothing was loaded."""
        path = filedialog.askopenfilename(parent=self.root)
        if not path:
            return None, None
        img = read_image(path)
        if img is None:
            messagebox.showerror("Can't open photo", f"This file isn't a readable image:\n{path}",
                                 parent=self.root)
            return None, None
        return img, os.path.basename(path)

    def load_background(self):
        img, name = self._ask_image()
        if img is None:
            return
        self.stop_live_feed()
        self.background, self.background_name = img, name
        self.pending = None
        self._draw_stage()
        self._refresh()

    def load_subject(self):
        img, _name = self._ask_image()
        if img is None:
            return
        for slider, value in ((self.size_slider, -1), (self.rotation_slider, 0),
                              (self.contrast_slider, 10), (self.brightness_slider, 0)):
            slider.set(value, notify=False)
        self.subject_original = img
        self.update_subject()
        self._refresh()

    def set_output_dir(self):
        self.output_dir = filedialog.askdirectory(parent=self.root) or self.output_dir
        self._refresh()

    def _ask_output_dir_once(self):
        if not self.output_dir:
            self.set_output_dir()
        return self.output_dir

    # --- live background ----------------------------------------------------
    def toggle_live_feed(self, mode):
        """Start a live background, or freeze it on the current frame."""
        if self.live_mode == mode:
            self.stop_live_feed()
        else:
            self.start_live_feed(mode)
        self._refresh()

    def start_live_feed(self, mode):
        self.stop_live_feed()
        if mode == "webcam":
            self.capture = cv2.VideoCapture(0)
            if not self.capture.isOpened():
                self.stop_live_feed()
                messagebox.showerror("No webcam", "No webcam could be opened. Check that it is "
                                     "connected and not in use by another app.", parent=self.root)
                return
        self.pending = None
        self.live_mode = mode
        self._update_live_feed()

    def stop_live_feed(self):
        self.live_mode = None
        if self._live_job is not None:
            self.root.after_cancel(self._live_job)
            self._live_job = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _update_live_feed(self):
        """Grab one frame and reschedule itself (runs on the Tk main thread)."""
        webcam = self.live_mode == "webcam"
        delay = WEBCAM_INTERVAL_MS if webcam else SCREENGRAB_INTERVAL_MS
        if not self.pending:          # hold still while a paste is being judged
            if webcam:
                ok, frame = self.capture.read()
            else:
                ok = True
                frame = cv2.cvtColor(np.array(pyautogui.screenshot()), cv2.COLOR_RGB2BGR)
            if ok:
                first = self.background is None
                self.background, self.background_name = fit_to_frame(frame), None
                self._draw_stage()
                if first:
                    self._refresh()
        self._live_job = self.root.after(delay, self._update_live_feed)

    # --- subject editing ----------------------------------------------------
    def _on_subject_slider(self, _value=None):
        """Redraw the subject once the slider settles; rotating can be slow."""
        if self._subject_job is not None:
            self.root.after_cancel(self._subject_job)
        self._subject_job = self.root.after(150, self.update_subject)

    def update_subject(self):
        """Apply size, rotation and brightness settings to the subject."""
        if self._subject_job is not None:
            self.root.after_cancel(self._subject_job)
            self._subject_job = None
        if self.subject_original is None:
            return

        spread = self.random_size_slider.get()
        scale = size_to_scale(self.size_slider.get() + random.randint(-spread, spread))
        angle = random.randint(0, 360) if self.random_angle.get() else self.rotation_slider.get()

        img = ndimage.rotate(self.subject_original, angle) if angle else self.subject_original
        if scale != 1:
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        img = cv2.convertScaleAbs(img, alpha=self.contrast_slider.get() / 10,
                                  beta=self.brightness_slider.get())

        self.subject = img
        self._photos["subject"] = to_photo(shrink_to(img, SUBJECT_PREVIEW), self.root)
        self.subject_view.config(image=self._photos["subject"], text="")

    # --- pasting and saving -------------------------------------------------
    def _spot(self, event):
        """The normalised position in the photo under the cursor, or None."""
        if self._stage_rect is None or self.subject is None:
            return None
        x, y, w, h = self._stage_rect
        x_n, y_n = (event.x - x) / w, (event.y - y) / h
        return (x_n, y_n) if 0 <= x_n <= 1 and 0 <= y_n <= 1 else None

    def _on_mouse_move(self, event):
        """Outline where the subject would land."""
        self.stage.delete("outline")
        spot = self._spot(event)
        if spot:
            bg_h, bg_w = self.background.shape[:2]
            sub_h, sub_w = self.subject.shape[:2]
            self._draw_box("outline", *spot, sub_w / bg_w, sub_h / bg_h, dash=(4, 4))

    def on_click(self, event):
        spot = self._spot(event)
        if spot is None:
            return
        self.update_subject()
        subject, mask = extract_subject(self.subject)
        composite = self.background.copy()
        region = paste_subject(composite, subject, mask, *spot)
        if region is None:
            return
        self.pending = (composite, region)
        self._draw_stage()
        self._refresh()

    def _on_save_key(self, _event):
        if self.tab.get() == "create":
            self.save_pending()

    def save_pending(self):
        if self.pending is None or not self._ask_output_dir_once():
            return
        try:
            name = self.save(*self.pending)
        except OSError as error:
            messagebox.showerror("Not saved", str(error), parent=self.root)
            return
        self._finish(f"Saved {name}.jpg and .txt")

    def discard(self):
        if self.pending is not None and self.tab.get() == "create":
            self._finish()

    def _finish(self, message=None):
        self.pending = None
        self._draw_stage()
        self._refresh(message)

    def save(self, composite, region):
        """Write the image and its YOLO annotation. Returns the name they share."""
        stamp = datetime.datetime.now().strftime("%Y_%m_%d[%H%M%S]")
        name = unique = f"fake_image_{stamp}"
        count = 2
        while os.path.exists(os.path.join(self.output_dir, unique + ".jpg")):
            unique = f"{name}_{count}"
            count += 1
        base_path = os.path.join(self.output_dir, unique)
        cv2.imencode(".jpg", composite)[1].tofile(base_path + ".jpg")

        h, w = composite.shape[:2]
        x_c, y_c, box_w, box_h = yolo_bbox(region, w, h)
        with open(base_path + ".txt", "w") as f:
            f.write(f"0 {x_c:.6f} {y_c:.6f} {box_w:.6f} {box_h:.6f}\n")
        return unique

    def on_close(self):
        self.stop_live_feed()
        if self._subject_job is not None:
            self.root.after_cancel(self._subject_job)
        self.filter_tab.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    FakeImageGenerator(root)
    root.mainloop()
