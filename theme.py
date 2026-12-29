"""Look of the app: colours, fonts, ttk styles and a slider with a live value.

The surroundings are neutral grey, as in photo editors, so they don't change how
the colours in a photo look. Yellow marks one thing at a time: the annotation
box, the selection, or the main action.
"""
import ctypes
import sys
import tkinter as tk
from tkinter import ttk

STAGE = "#3b3b3b"             # behind photos
PANEL = "#2b2b2b"             # controls
CONTROL = "#4a4a4a"           # buttons and slider tracks
HOVER = "#5a5a5a"
TEXT = "#f0f0f0"
MUTED = "#b8b8b8"
OFF = "#808080"               # disabled text
ACCENT = "#f2c230"
ACCENT_HOVER = "#ffd75e"
ON_ACCENT = "#1e1e1e"

BODY = ("Segoe UI", 10)
HEADING = ("Bahnschrift", 13)
TITLE = ("Bahnschrift", 20)


def apply_theme(root):
    root.configure(bg=PANEL)
    style = ttk.Style(root)
    style.theme_use("clam")       # the built-in theme that allows recolouring
    style.configure(".", background=PANEL, foreground=TEXT, font=BODY, bordercolor=PANEL,
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=CONTROL, focuscolor=ACCENT)

    style.configure("Stage.TFrame", background=STAGE)
    for name, options in {
        "Muted.TLabel": {"foreground": MUTED},
        "Heading.TLabel": {"font": HEADING},
        "Stage.TLabel": {"background": STAGE},
        "StageMuted.TLabel": {"background": STAGE, "foreground": MUTED},
        "StageHeading.TLabel": {"background": STAGE, "font": HEADING},
        "StageTitle.TLabel": {"background": STAGE, "font": TITLE},
    }.items():
        style.configure(name, **options)

    def button(name, color, hover, text=TEXT, padding=(12, 6), **options):
        style.configure(name, background=color, foreground=text, padding=padding, relief="flat",
                        bordercolor=color, lightcolor=color, darkcolor=color, **options)
        shades = [("disabled", PANEL), ("active", hover)]
        # The border turns yellow when reached with the keyboard
        style.map(name, background=shades, lightcolor=shades, darkcolor=shades,
                  bordercolor=[("focus", ACCENT), *shades], foreground=[("disabled", OFF)])

    button("TButton", CONTROL, HOVER)
    button("TMenubutton", CONTROL, HOVER, arrowcolor=TEXT)
    button("Primary.TButton", ACCENT, ACCENT_HOVER, text=ON_ACCENT)
    button("Tile.TButton", STAGE, HOVER, padding=6)
    button("SelectedTile.TButton", STAGE, HOVER, padding=6)
    style.configure("SelectedTile.TButton", relief="solid", borderwidth=2)
    style.map("SelectedTile.TButton", **{edge: [("!disabled", ACCENT)] for edge in
                                         ("bordercolor", "lightcolor", "darkcolor")})

    # Radio buttons drawn as tabs
    button("Tab.Toolbutton", PANEL, CONTROL, text=MUTED, padding=(16, 8), font=HEADING)
    button("View.Toolbutton", PANEL, CONTROL, text=MUTED)
    for name in ("Tab.Toolbutton", "View.Toolbutton"):
        style.map(name, background=[("selected", STAGE), ("active", CONTROL)],
                  foreground=[("disabled", OFF), ("selected", ACCENT), ("active", TEXT)])

    style.configure("TCheckbutton", indicatorbackground=CONTROL, indicatorforeground=ON_ACCENT)
    style.map("TCheckbutton", background=[("active", PANEL)],
              indicatorbackground=[("selected", ACCENT)])
    # clam outlines a slider's track in the handle's colour, so borrow a plain track
    style.element_create("Plain.trough", "from", "default", "Horizontal.Scale.trough")
    for name, back in (("Horizontal.TScale", PANEL), ("Stage.Horizontal.TScale", STAGE)):
        style.layout(name, [("Plain.trough", {"sticky": "nswe", "children": [
            ("Horizontal.Scale.slider", {"side": "left", "sticky": ""})]})])
        style.configure(name, troughrelief="flat", borderwidth=0)
        style.configure(name, background=ACCENT, bordercolor=back, lightcolor=CONTROL,
                        darkcolor=CONTROL, sliderlength=16, gripcount=0)
        style.map(name, background=[("disabled", HOVER), ("active", ACCENT_HOVER)],
                  lightcolor=[("focus", TEXT)], darkcolor=[("focus", TEXT)])
    style.configure("Vertical.TScrollbar", background=HOVER, troughcolor=STAGE, arrowcolor=TEXT,
                    bordercolor=STAGE, lightcolor=HOVER, darkcolor=HOVER, gripcount=0)
    style.map("Vertical.TScrollbar", background=[("disabled", STAGE)],
              lightcolor=[("disabled", STAGE)], darkcolor=[("disabled", STAGE)])


def dark_title_bar(root):
    """Match the Windows title bar to the app. Does nothing elsewhere."""
    if sys.platform != "win32":
        return
    root.update_idletasks()
    on = ctypes.c_int(1)
    use_dark_mode = 20
    try:
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(int(root.wm_frame(), 16)), use_dark_mode,
            ctypes.byref(on), ctypes.sizeof(on))
    except (AttributeError, OSError):
        pass                      # older Windows keeps its light title bar


def menu(parent):
    return tk.Menu(parent, tearoff=False, bg=PANEL, fg=TEXT, activebackground=ACCENT,
                   activeforeground=ON_ACCENT, bd=0, font=BODY)


def enable(widget, on):
    widget.state(["!disabled" if on else "disabled"])


class Slider(ttk.Frame):
    """One line: name, track, current value. Whole numbers only."""

    def __init__(self, parent, label, low, high, value, on_change, show=str, stage=False):
        super().__init__(parent, style="Stage.TFrame" if stage else "TFrame")
        self.on_change, self.show_value = on_change, show
        text = "Stage.TLabel" if stage else "TLabel"
        ttk.Label(self, text=label, style=text, width=11).pack(side="left")
        self.value_label = ttk.Label(self, style=text, width=8, anchor="e")
        self.value_label.pack(side="right")
        self.scale = ttk.Scale(self, from_=low, to=high,
                               style="Stage.Horizontal.TScale" if stage else "Horizontal.TScale")
        self.scale.pack(side="left", fill="x", expand=True)
        self.scale.bind("<Button-1>", self._jump)
        self._value = None
        self.set(value, notify=False)
        self.scale.config(command=self._moved)

    def _jump(self, event):
        """Clicking the track moves the handle there, ready to drag."""
        self.scale.focus_set()
        if self.scale.instate(["!disabled"]) and "slider" not in self.scale.identify(event.x, event.y):
            self.scale.set(self.scale.get(event.x, event.y))
            self.scale.update_idletasks()

    def _moved(self, value):
        self._store(round(float(value)), notify=True)

    def _store(self, value, notify):
        if value == self._value:
            return
        self._value = value
        self.value_label.config(text=self.show_value(value))
        if notify:
            self.on_change(value)

    def get(self):
        return self._value

    def set(self, value, notify=True):
        self._store(value, notify)
        self.scale.set(value)

    def enable(self, on):
        enable(self.scale, on)
        self.value_label.config(text=self.show_value(self._value) if on else "")
