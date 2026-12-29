import importlib.util
import os
import sys
import tempfile
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location(
    "generator", os.path.join(ROOT, "Fake Image Generator GUI_v2.py"))
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class PasteAndSaveTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"no display: {error}")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = generator.FakeImageGenerator(self.root)
        self.addCleanup(self.app.on_close)
        self.app.output_dir = tmp.name
        self.background = np.full((300, 400, 3), 90, np.uint8)
        subject = np.zeros((40, 60, 3), np.uint8)
        subject[8:32, 10:50] = 230
        for img, load in ((self.background, self.app.load_background),
                          (subject, self.app.load_subject)):
            with mock.patch.object(self.app, "_ask_image", return_value=(img, "x.png")):
                load()
        self.root.update()

    def click(self, x_n, y_n):
        x, y, w, h = self.app._stage_rect
        self.app.on_click(SimpleNamespace(x=x + x_n * w, y=y + y_n * h))

    def files(self):
        return sorted(os.listdir(self.app.output_dir))

    def test_paste_waits_for_save_and_labels_the_right_place(self):
        self.click(0.25, 0.5)
        self.assertEqual(self.files(), [])
        self.app.save_pending()
        jpg, txt = self.files()
        self.assertTrue(jpg.endswith(".jpg"))
        with open(os.path.join(self.app.output_dir, txt)) as f:
            cls, x, y, w, h = map(float, f.read().split())
        self.assertEqual(cls, 0)
        self.assertAlmostEqual(x, 0.25, delta=0.01)
        self.assertAlmostEqual(y, 0.5, delta=0.01)
        self.assertAlmostEqual(w, 63 / 400, delta=0.001)
        self.assertAlmostEqual(h, 43 / 300, delta=0.001)
        saved = generator.read_image(os.path.join(self.app.output_dir, jpg))
        self.assertEqual(saved.shape, self.background.shape)
        self.assertGreater(saved[150, 100].min(), 200)      # the subject is in it
        self.assertLess(abs(int(saved[20, 380, 0]) - 90), 5)  # the drawn box is not
        self.assertIsNone(self.app.pending)

    def test_discard_saves_nothing_and_keeps_the_background_clean(self):
        self.click(0.5, 0.5)
        self.app.discard()
        self.app.save_pending()
        self.assertEqual(self.files(), [])
        self.assertTrue((self.app.background == 90).all())

    def test_quick_saves_do_not_overwrite_each_other(self):
        for _ in range(3):
            self.click(0.5, 0.5)
            self.app.save_pending()
        self.assertEqual(len(self.files()), 6)

    def test_clicking_beside_the_photo_does_nothing(self):
        self.click(1.2, 0.5)
        self.assertIsNone(self.app.pending)


if __name__ == "__main__":
    unittest.main()
