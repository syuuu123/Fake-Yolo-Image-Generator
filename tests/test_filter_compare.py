import json
import os
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import filter_compare as fc


def photo(h=90, w=120):
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


class FilterTests(unittest.TestCase):
    def test_every_filter_keeps_size_type_and_input(self):
        for shape in ((90, 120), (3, 2), (1, 1)):
            img = photo(*shape)
            before = img.copy()
            for name in fc.FILTERS:
                for strength in (0, 50, 100):
                    for scale in (1.0, 0.15):
                        with self.subTest(name=name, shape=shape, strength=strength, scale=scale):
                            out = fc.apply_step(img, fc.make_step(name, strength), scale)
                            self.assertEqual(out.shape, img.shape)
                            self.assertEqual(out.dtype, np.uint8)
                            np.testing.assert_array_equal(img, before)

    def test_strength_changes_tunable_filters_only(self):
        for name, spec in fc.FILTERS.items():
            with self.subTest(name=name):
                changed = fc.make_step(name, 0) != fc.make_step(name, 100)
                self.assertEqual(changed, spec.tunable)

    def test_steps_run_in_order(self):
        a, b = fc.make_step("clahe", 50), fc.make_step("sharpen", 80)
        img = photo()
        expected = fc.apply_step(fc.apply_step(img, a), b)
        np.testing.assert_array_equal(fc.apply_steps(img, [a, b]), expected)
        self.assertFalse(np.array_equal(fc.apply_steps(img, [b, a]), expected))

    def test_green_channel_shows_only_green(self):
        img = photo()
        out = fc.apply_step(img, fc.make_step("green_channel"))
        for channel in range(3):
            np.testing.assert_array_equal(out[:, :, channel], img[:, :, 1])

    def test_black_hat_lights_up_dark_lines_and_top_hat_bright_ones(self):
        img = np.full((100, 100, 3), 128, np.uint8)
        img[:, 30:33] = 40       # dark line, like a vessel
        img[:, 70:73] = 220      # bright line
        black = fc.apply_step(img, fc.make_step("black_hat"))
        top = fc.apply_step(img, fc.make_step("top_hat"))
        self.assertEqual((black[50, 31, 0], black[50, 71, 0]), (255, 0))
        self.assertEqual((top[50, 31, 0], top[50, 71, 0]), (0, 255))

    def test_black_hat_ignores_a_thin_black_margin_but_keeps_lines_at_the_edge(self):
        img = np.full((100, 100, 3), 128, np.uint8)
        img[:, :6] = 0           # black strip outside the retina
        img[:, 50:53] = 40       # vessel running off the top and bottom
        out = fc.apply_step(img, fc.make_step("black_hat"))
        self.assertEqual(out[:, :6].max(), 0)
        self.assertEqual(out[2, 51, 0], 255)      # only the outermost pixels may fade
        self.assertEqual(out[50, 51, 0], 255)

    def test_value_groups_leaves_only_that_many_values(self):
        ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
        for strength, groups in ((0, 10), (50, 6), (100, 2)):
            step = fc.make_step("value_groups", strength)
            self.assertEqual(step["params"], {"groups": groups})
            out = fc.apply_step(ramp, step)[0, :, 0].astype(int)
            self.assertEqual(len(np.unique(out)), groups)
            self.assertTrue((np.diff(out) >= 0).all())    # dark stays darker than light

    def test_value_groups_keeps_flat_areas_as_they_are(self):
        img = np.zeros((20, 20, 3), np.uint8)
        img[:, 10:] = 255
        np.testing.assert_array_equal(fc.apply_step(img, fc.make_step("value_groups", 100)), img)

    def test_upper_values_keeps_bright_pixels_and_blacks_out_the_rest(self):
        img = np.zeros((10, 30, 3), np.uint8)
        img[:, :10] = 60                  # dark
        img[:, 10:20] = (150, 200, 250)   # bright, coloured
        img[:, 20:] = 255
        step = fc.make_step("upper_values", 50)
        self.assertEqual(step["params"], {"cutoff": 128})
        out = fc.apply_step(img, step)
        self.assertEqual(out[:, :10].max(), 0)
        np.testing.assert_array_equal(out[:, 10:], img[:, 10:])   # untouched, colour too

    def test_upper_values_ends_of_the_slider(self):
        img = photo()
        np.testing.assert_array_equal(fc.apply_step(img, fc.make_step("upper_values", 0)), img)
        white = np.full_like(img, 255)
        np.testing.assert_array_equal(fc.apply_step(white, fc.make_step("upper_values", 100)), white)


class SaveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def test_replaying_the_json_reproduces_the_png(self):
        img = photo()
        for name in fc.FILTERS:
            with self.subTest(name=name):
                steps = [fc.make_step("clahe", 37), fc.make_step(name, 63)]
                png, tuning = fc.save_result(self.dir, "eye.jpg", fc.apply_steps(img, steps), steps)
                with open(tuning, encoding="utf-8") as f:
                    data = json.load(f)
                self.assertEqual(data["filters"], steps)
                self.assertEqual(data["source_image"], "eye.jpg")
                self.assertEqual(data["output_image"], os.path.basename(png))
                self.assertEqual(data["image_size"], {"width": 120, "height": 90})
                np.testing.assert_array_equal(
                    fc.read_image(png), fc.apply_steps(img, data["filters"]))

    def test_saving_twice_keeps_both(self):
        first = fc.save_result(self.dir, "eye.jpg", photo(), [])
        second = fc.save_result(self.dir, "eye.jpg", photo(), [])
        self.assertEqual(len(set(first + second)), 4)
        self.assertEqual(len(os.listdir(self.dir)), 4)

    def test_non_english_name_and_long_mix(self):
        steps = [fc.make_step("grayscale", 50)] * 60
        png, _ = fc.save_result(self.dir, "眼睛é.jpg", photo(), steps)
        self.assertTrue(os.path.basename(png).startswith("眼睛é_"))
        self.assertIsNotNone(fc.read_image(png))

    def test_live_frame_has_no_source(self):
        _, tuning = fc.save_result(self.dir, None, photo(), [])
        with open(tuning, encoding="utf-8") as f:
            data = json.load(f)
        self.assertIsNone(data["source_image"])
        self.assertEqual(data["filters"], [])

    def test_failed_json_is_named_in_the_error(self):
        with mock.patch.object(fc.json, "dump", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "photo was saved.*tuning"):
                fc.save_result(self.dir, "eye.jpg", photo(), [])

    def test_unreadable_image_returns_none(self):
        path = os.path.join(self.dir, "bad.jpg")
        open(path, "w").close()
        self.assertIsNone(fc.read_image(path))
        self.assertIsNone(fc.read_image(os.path.join(self.dir, "missing.jpg")))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"no display: {error}")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.shown = {}
        self.window = fc.FilterTab(self.root, lambda: (None, None), lambda: None)
        self.addCleanup(self.window.close)
        show = self.window._show

        def record(widget, img):
            self.shown[widget] = img
            show(widget, img)

        self.window._show = record
        self.img = photo()
        self.window.set_image(self.img, "eye.jpg")
        self.window.show_pipeline()

    def wait(self):
        end = time.time() + 20
        while self.window.result is None:
            self.root.update()
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.005)

    def check(self, names):
        """Every row's before and after must match running the layers by hand."""
        self.wait()
        steps = self.window.steps
        self.assertEqual([s["name"] for s in steps], names)
        self.assertEqual(len(self.window.rows), len(names))
        for i, row in enumerate(self.window.rows):
            np.testing.assert_array_equal(self.shown[row.before], fc.apply_steps(self.img, steps[:i]))
            np.testing.assert_array_equal(self.shown[row.after], fc.apply_steps(self.img, steps[:i + 1]))
        np.testing.assert_array_equal(self.window.result, fc.apply_steps(self.img, steps))

    def test_add_move_tune_and_remove_layers(self):
        for name in ("green_channel", "clahe", "black_hat"):
            self.window.add_layer(name)
        self.check(["green_channel", "clahe", "black_hat"])
        self.window.move_layer(2, -1)
        self.check(["green_channel", "black_hat", "clahe"])
        self.window.rows[1].slider.set(90)
        self.root.update()
        self.assertEqual(self.window.steps[1], fc.make_step("black_hat", 90))
        self.assertIsNone(self.window.result)     # nothing stale can be saved
        self.check(["green_channel", "black_hat", "clahe"])
        self.window.remove_layer(0)
        self.check(["black_hat", "clahe"])
        self.window.undo()
        self.check(["black_hat"])
        self.window.reset()
        self.check([])

    def test_same_filter_can_be_used_twice_with_its_own_strength(self):
        self.window.add_layer("sharpen")
        self.window.add_layer("sharpen")
        self.window.rows[0].slider.set(10)
        self.root.update()
        self.check(["sharpen", "sharpen"])
        self.assertNotEqual(self.window.steps[0], self.window.steps[1])

    def test_filters_added_in_the_grid_become_layers(self):
        self.window.show_grid()
        self.window.select("clahe")
        self.window.slider.set(20)
        self.root.update()
        self.window.add()
        self.window.show_pipeline()
        self.check(["clahe"])
        self.assertEqual(self.window.rows[0].slider.get(), 20)


if __name__ == "__main__":
    unittest.main()
