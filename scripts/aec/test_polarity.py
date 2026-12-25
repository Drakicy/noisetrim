"""Closed-form controls for the polarity test."""

import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from calls import HOP, RATE, Call
from polarity import decompose, measure, portions
from scipy import signal


class Polarity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.voice, self.far = rng.normal(size=(2, 32 * HOP))
        self.far *= 2 * np.linalg.norm(self.voice) / np.linalg.norm(self.far)

    def test_linear_response(self):
        v, e = self.voice, self.far
        plus, minus, absent = 0.5 * v + 0.25 * e, -0.5 * v + 0.25 * e, 0.125 * e
        score = decompose(v, e, plus, minus, absent)
        self.assertAlmostEqual(score["gain_db"], 20 * np.log10(0.5))
        self.assertAlmostEqual(score["odd_sdr_db"], 10 * np.log10(4))
        self.assertAlmostEqual(score["paired_sdr_db"], 10 * np.log10(2))
        self.assertAlmostEqual(score["change_vs_voice_db"], 20 * np.log10(0.25))
        self.assertAlmostEqual(score["even_reduction_db"], 20 * np.log10(4))
        self.assertAlmostEqual(score["far_reduction_db"], 20 * np.log10(8))

    def test_loud_identical_echo_never_counts_as_voice(self):
        v = self.voice
        score = decompose(v, 20 * v, 20 * v, 20 * v, 20 * v)
        self.assertEqual(score["gain_db"], -100)
        self.assertAlmostEqual(score["odd_sdr_db"], 0)
        self.assertAlmostEqual(score["even_reduction_db"], 0)
        self.assertAlmostEqual(score["change_vs_voice_db"], -100)

    def test_polarity_sensitive_processor(self):
        v, e = self.voice, self.far
        y = lambda x: np.tanh(x) + 0.2 * x**2
        score = decompose(v, e, y(e + v), y(e - v), y(e))
        mse = np.mean(((y(e + v) - v) ** 2 + (y(e - v) + v) ** 2) / 2)
        self.assertAlmostEqual(score["paired_sdr_db"], 10 * np.log10(np.mean(v**2) / mse))

    def test_boundaries(self):
        v = np.zeros(48 * HOP)
        v[8 * HOP : 18 * HOP] = 0.1
        parts = portions(v, (0, len(v)))
        self.assertEqual(parts["onset"], slice(8 * HOP, 18 * HOP))
        self.assertEqual(parts["ending"], parts["onset"])
        with self.assertRaises(ValueError):
            portions(v, (0, 6 * HOP))
        with self.assertRaises(ValueError):
            decompose(v, v, v, v, v[:-1])

    def test_replays_share_the_same_headroom(self):
        v, e = self.voice, self.far
        playback = np.column_stack((e, -e)) * 0.02
        call = Call(e + v, playback, v, "test", 5, (0, len(v)))
        seen = []

        def identity(runner, folder, mic, reference, batch, checkpoint, recovery):
            x, rate = sf.read(mic)
            self.assertEqual(rate, RATE)
            self.assertEqual(batch, 5)
            self.assertLessEqual(np.max(abs(x)), 0.961)
            np.testing.assert_allclose(sf.read(reference)[0], playback, atol=1e-7)
            seen.append(x)
            h = signal.sosfilt(signal.butter(2, 80, "high", fs=RATE, output="sos"), x)
            return np.column_stack((h, h, h))

        with patch("polarity.replay", identity):
            rows = measure(call, None)
        self.assertEqual(len(seen), 3)
        np.testing.assert_allclose((seen[0] + seen[1]) / 2, seen[2], atol=1e-7)
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertAlmostEqual(row["gain_db"], 0, places=5)
            self.assertAlmostEqual(row["even_reduction_db"], 0, places=5)
