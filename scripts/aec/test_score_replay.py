"""Small offline replay packs must keep audio, identity controls and timings paired."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from calls import HOP, LENGTH, RATE
from score_replay import clip, score, write_csv


class ReplayPack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def manifest(self, cases):
        with (self.root / "cases.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("name", "split", "scenario", "packet_ms"))
            for k, s in cases:
                writer.writerow((k, s, k, 50))

    def test_control_checks_same_capture_and_reports_both_timelines(self):
        self.manifest([("headphones", "development"), ("headphones-silent", "development")])
        zero = np.zeros((LENGTH, 3), dtype="f")
        for stem in ("headphones", "headphones-silent"):
            sf.write(self.root / f"{stem}.wav", zero, RATE, subtype="FLOAT")
        timing = self.root / "headphones.wav.timing"
        timing.write_text(f"0,{HOP * 5}\n{HOP * 4},{HOP * 5}\n")
        active, silent = score(self.root, self.root, "development")
        self.assertEqual(active["aec_unchanged"], 1)
        self.assertEqual(active["out_unchanged"], 1)
        self.assertEqual(active["hold_ms"], 40)
        self.assertEqual(active["extra_ms"], 0)
        self.assertNotIn("hold_ms", silent)
        output = self.root / "scores.csv"
        write_csv([active, silent], output)
        with self.assertRaises(FileExistsError):
            write_csv([active], output)
        zero[0, 0] = 0.125
        sf.write(self.root / "headphones.wav", zero, RATE, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "Mismatched microphone"):
            score(self.root, self.root, "all")

    def test_missing_duplicate_and_unpaired_rows(self):
        self.manifest([("headphones", "development")])
        with self.assertRaisesRegex(ValueError, "same split"):
            score(self.root, self.root, "all")
        with self.assertRaisesRegex(ValueError, "Missing"):
            score(self.root, self.root, "final")
        sf.write(self.root / "headphones.wav", np.zeros((LENGTH, 3), dtype="f"), RATE)
        with self.assertRaisesRegex(ValueError, "both audible and silent"):
            score(self.root, self.root, "all")
        self.manifest([("a", "development"), ("a", "development")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score(self.root, self.root, "all")

    def test_expected_duration_and_mono_targets(self):
        with self.assertRaises(ValueError):
            clip(self.root, "../missing.wav")
        wave = np.zeros((LENGTH, 2), dtype="f")
        sf.write(self.root / "stereo.wav", wave, RATE)
        with self.assertRaises(ValueError):
            clip(self.root, "stereo.wav")
        self.assertEqual(clip(self.root, "stereo.wav", playback=True).shape, wave.shape)
        sf.write(self.root / "short.wav", wave[:HOP, 0], RATE)
        with self.assertRaises(ValueError):
            clip(self.root, "short.wav")
