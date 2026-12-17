"""Fake YOLO image generator.

Load a background (image file, webcam or screen grab) and a subject image,
then click on the background to paste the subject there. A preview window
opens: press 'S' to save the composite as a .jpg together with a YOLO
annotation .txt (class 0), or any other key to discard it.
"""
import datetime
import os
import random
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import pyautogui
from PIL import Image, ImageTk
from scipy import ndimage

MAX_DISPLAY_DIM = 1000        # images with a longer side are shrunk to this
BBOX_PADDING_PX = 3           # extra pixels added to the YOLO box size
WEBCAM_INTERVAL_MS = 30
SCREENGRAB_INTERVAL_MS = 1000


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


def to_photo(bgr_img):
    """Convert a BGR OpenCV image into a Tk PhotoImage."""
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)))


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
class FakeImageGenerator:
    def __init__(self, root):
        self.root = root
        root.title("Fake Image Synthesizer")
        root.geometry("1300x800")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.background = None        # BGR background image
        self.subject_original = None  # BGR subject image as loaded
        self.subject = None           # subject after size/rotation/brightness edits
        self.output_dir = None
        self.mouse_xy = (0.0, 0.0)    # normalised cursor position on background

        self.live_mode = None         # None, "webcam" or "screengrab"
        self.capture = None           # cv2.VideoCapture while webcam is on
        self._live_job = None         # pending root.after() id of the live loop
        self._photos = {}             # keeps PhotoImages alive (Tk does not)

        self._build_widgets()

    # --- layout -------------------------------------------------------------
    def _build_widgets(self):
        tk.Button(self.root, text="Get Background Image",
                  command=self.load_background).place(x=5, y=5)
        tk.Button(self.root, text="Turn On Webcam",
                  command=lambda: self.start_live_feed("webcam")).place(x=150, y=5)
        tk.Button(self.root, text="Turn On Screen Grab",
                  command=lambda: self.start_live_feed("screengrab")).place(x=270, y=5)

        self.canvas_back = tk.Canvas(self.root, bg="black", cursor="tcross",
                                     highlightthickness=0)
        self.canvas_back.place(x=5, y=40)
        self.canvas_back.bind("<Motion>", self.on_mouse_move)
        self.canvas_back.bind("<ButtonPress-1>", self.on_click)

        tk.Button(self.root, text="Get Subject Image",
                  command=self.load_subject).place(x=1005, y=5)
        self.canvas_sub = tk.Canvas(self.root, bg="black", width=200, height=200,
                                    highlightthickness=0)
        self.canvas_sub.place(x=1005, y=40)

        x = 1010
        self.size_slider = self._slider("Subject Size", -20, 2, x, 250)
        self.random_size_slider = self._slider("Randomize", 0, 3, x + 100, 250, toggle=True)
        self.rotation_slider = self._slider("Rotation Angle", 0, 360, x, 320)
        self.random_angle_slider = self._slider("Randomize", 0, 1, x + 100, 320, toggle=True)
        self.brighten_slider = self._slider("Brighten", 1, 3, x, 390, initial=1)
        self.darken_slider = self._slider("Darken", -127, 127, x, 460)

        tk.Button(self.root, text="Set Output Path",
                  command=self.set_output_dir).place(x=x, y=530)

    def _slider(self, label, low, high, x, y, initial=0, toggle=False):
        """Create a slider. Non-toggle sliders refresh the subject preview on release."""
        slider = tk.Scale(self.root, from_=low, to=high, orient="horizontal", label=label,
                          sliderlength=50 if toggle else 20, length=100)
        slider.set(initial)
        slider.place(x=x, y=y)
        if not toggle:
            slider.bind("<ButtonRelease-1>", lambda _event: self.update_subject())
        return slider

    def _show(self, canvas, bgr_img):
        """Draw an image on a canvas and resize the canvas to match."""
        photo = to_photo(bgr_img)
        self._photos[canvas] = photo
        canvas.config(width=photo.width(), height=photo.height())
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)

    # --- loading ------------------------------------------------------------
    @staticmethod
    def _ask_image():
        path = filedialog.askopenfilename()
        return cv2.imread(path) if path else None

    def load_background(self):
        self.stop_live_feed()
        img = self._ask_image()
        if img is None:
            return
        self.background = img
        self._show(self.canvas_back, fit_to_frame(img))

    def load_subject(self):
        img = self._ask_image()
        if img is None:
            return
        self.size_slider.set(0)
        self.brighten_slider.set(1)
        self.darken_slider.set(0)
        self.subject_original = img
        self.subject = img.copy()
        self._show(self.canvas_sub, fit_to_frame(img))

    def set_output_dir(self):
        self.output_dir = filedialog.askdirectory() or self.output_dir

    # --- live background ----------------------------------------------------
    def start_live_feed(self, mode):
        self.stop_live_feed()
        if mode == "webcam":
            self.capture = cv2.VideoCapture(0)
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
        if self.live_mode == "webcam":
            ok, frame = self.capture.read()
            delay = WEBCAM_INTERVAL_MS
        else:
            frame = cv2.cvtColor(np.array(pyautogui.screenshot()), cv2.COLOR_RGB2BGR)
            ok, delay = True, SCREENGRAB_INTERVAL_MS

        if ok:
            self.background = fit_to_frame(frame)
            self._show(self.canvas_back, self.background)
        self._live_job = self.root.after(delay, self._update_live_feed)

    # --- subject editing ----------------------------------------------------
    def update_subject(self):
        """Apply size, rotation and brightness settings to the subject."""
        if self.subject_original is None:
            return

        spread = self.random_size_slider.get()
        scale = size_to_scale(self.size_slider.get() + random.randint(-spread, spread))
        if self.random_angle_slider.get():
            angle = random.randint(0, 360)
        else:
            angle = self.rotation_slider.get()
        alpha, beta = self.brighten_slider.get(), self.darken_slider.get()
        print(f"Subject: scale={scale:.3f} angle={angle} brighten={alpha} darken={beta}")

        img = ndimage.rotate(self.subject_original, angle)
        if scale != 1:
            h, w = img.shape[:2]
            img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        self.subject = img
        self._show(self.canvas_sub, img)

    # --- compositing and saving -------------------------------------------
    def on_mouse_move(self, event):
        w, h = self.canvas_back.winfo_width(), self.canvas_back.winfo_height()
        self.mouse_xy = (event.x / w, event.y / h)

    def on_click(self, _event):
        if self.background is None or self.subject_original is None:
            print("Load a background and a subject image first.")
            return

        self.update_subject()
        subject, mask = extract_subject(self.subject)
        composite = self.background.copy()
        region = paste_subject(composite, subject, mask, *self.mouse_xy)
        if region is None:
            return

        self._show(self.canvas_back, fit_to_frame(composite))
        self.preview_and_save(composite, region)

    def preview_and_save(self, composite, region):
        cv2.imshow("Press 'S' to save", fit_to_frame(composite))
        key = cv2.waitKey(0)
        cv2.destroyAllWindows()
        if key in (ord("s"), ord("S")):
            self.save(composite, region)

    def save(self, composite, region):
        """Write the composite image and its YOLO annotation to the output dir."""
        if not self.output_dir:
            self.set_output_dir()
            if not self.output_dir:
                print("No output folder selected - image not saved.")
                return

        stamp = datetime.datetime.now().strftime("%Y_%m_%d[%H%M%S]")
        base_path = os.path.join(self.output_dir, f"fake_image_{stamp}")
        cv2.imwrite(base_path + ".jpg", composite)

        h, w = composite.shape[:2]
        x_c, y_c, box_w, box_h = yolo_bbox(region, w, h)
        with open(base_path + ".txt", "w") as f:
            f.write(f"0 {x_c:.6f} {y_c:.6f} {box_w:.6f} {box_h:.6f}\n")
        print(f"Saved {base_path}.jpg and .txt")

    def on_close(self):
        self.stop_live_feed()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    FakeImageGenerator(root)
    root.mainloop()
