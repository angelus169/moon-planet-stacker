"""Tests on small made-up videos, so no real footage is needed.

    python -m unittest discover tests
"""
import os
import struct
import sys
import tempfile
import unittest
import warnings

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stacker  # noqa: E402


def write_ser(path, frames, colour=0):
    """Write 8-bit frames as a SER video (colour 0 = mono, 8 = RGGB)."""
    height, width = frames[0].shape
    header = b"LUCAM-RECORDER" + struct.pack("<7i", 0, colour, 0, width, height, 8, len(frames))
    with open(path, "wb") as f:
        f.write(header.ljust(178, b"\0"))
        for frame in frames:
            f.write(frame.tobytes())


def surface(size=420, seed=1):
    """A crater-like surface with detail at several scales."""
    rng = np.random.default_rng(seed)
    noise = [cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), s) for s in (1.5, 4, 12)]
    return np.clip(125 + sum(26 * n / n.std() for n in noise), 20, 235)


def shaky(image, count, noise, seed=2, blur=1.0):
    """The same scene as seen through moving air by a noisy camera."""
    rng = np.random.default_rng(seed)
    height, width = image.shape
    for _ in range(count):
        dx, dy = rng.normal(0, 2, 2)
        moved = cv2.warpAffine(image, np.float64([[1, 0, dx], [0, 1, dy]]), (width, height), borderMode=cv2.BORDER_REFLECT)
        moved = cv2.GaussianBlur(moved, (0, 0), blur * rng.uniform(0.8, 1.5))
        yield np.clip(moved + rng.normal(0, noise, image.shape), 0, 255).astype("u1")


def likeness(a, b):
    """Best match of the middle of a inside b, fine detail only."""
    a, b = [(cv2.GaussianBlur(x.astype("f4"), (0, 0), 1) - cv2.GaussianBlur(x.astype("f4"), (0, 0), 6)) for x in (a, b)]
    h, w = a.shape
    a = a[h // 4:3 * h // 4, w // 4:3 * w // 4]
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED))
    return np.corrcoef(a.ravel(), b[y:y + a.shape[0], x:x + a.shape[1]].ravel())[0, 1]


class Reading(unittest.TestCase):
    def test_ser_frames_come_back_unchanged(self):
        frames = list(shaky(surface(64), 25, 5))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.ser")
            write_ser(path, frames, colour=8)
            video = stacker.Video(path)
            self.assertEqual((video.n, video.w, video.h, video.bayer), (25, 64, 64, "RGGB"))
            for i, frame in video.frames([0, 7, 24]):
                np.testing.assert_array_equal(np.squeeze(frame), frames[[0, 7, 24][i]])

    def test_too_short_and_unreadable_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            short = os.path.join(folder, "short.ser")
            write_ser(short, list(shaky(surface(64), 5, 5)))
            text = os.path.join(folder, "notes.mp4")
            with open(text, "w") as f:
                f.write("not a video" * 50)
            for path in (short, text):
                with self.assertRaises(ValueError):
                    stacker.Video(path)


class SharedMemory(unittest.TestCase):
    """Windows can refuse shared memory for a moment (error 1450)."""

    def open_with_failures(self, failures, code):
        calls = []

        class Fake:
            @staticmethod
            def SharedMemory(name):
                calls.append(name)
                if len(calls) <= failures:
                    raise OSError(22, "refused", None, code)
                return "memory"

        real, sleep = stacker.shared_memory, stacker.time.sleep
        stacker.shared_memory, stacker.time.sleep = Fake, lambda seconds: None
        try:
            return stacker.open_shared("x"), len(calls)
        finally:
            stacker.shared_memory, stacker.time.sleep = real, sleep

    @unittest.skipUnless(os.name == "nt", "Windows error codes")
    def test_retries_then_gives_up_politely(self):
        self.assertEqual(self.open_with_failures(5, 1450), ("memory", 6))
        self.assertIsNone(self.open_with_failures(999, 1450)[0])
        with self.assertRaises(OSError):
            self.open_with_failures(999, 2)


class Stacking(unittest.TestCase):
    def run_tool(self, frames, *options):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "clip.ser")
            write_ser(path, frames)
            argv, sys.argv = sys.argv, ["stacker.py", path, *options]
            try:
                self.assertEqual(stacker.main(), 0)
            finally:
                sys.argv = argv
            result = cv2.imread(os.path.join(folder, "Stacked", "clip.png"), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(result)
            self.assertTrue(os.path.exists(os.path.join(folder, "Stacked", "clip_16bit.tif")))
            return result

    def test_moon_stack_beats_a_single_frame(self):
        truth = surface()
        frames = list(shaky(truth, 80, 35))
        result = self.run_tool(frames, "--type", "moon")
        scale = max(1, round(result.shape[0] / truth.shape[0]))
        result = cv2.resize(result, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        stacked, single = likeness(result, truth), likeness(frames[0], truth)
        self.assertGreater(stacked, 0.8)
        self.assertLess(1 - stacked, (1 - single) / 2)  # stacking at least halves the error

    def test_planet_is_found_and_stacked(self):
        yy, xx = np.mgrid[:240, :320]
        disc = (np.hypot(xx - 160, yy - 120) < 40) * (150 + 35 * np.sin(yy / 4.0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # an empty half-stack shows up as one
            result = self.run_tool(list(shaky(disc, 120, 8)), "--type", "planet")
        self.assertGreater(result.max(), 150)
        self.assertLess(np.median(result[:10]), 10)


if __name__ == "__main__":
    unittest.main()
