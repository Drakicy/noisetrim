"""The local speaker recording must remain a known source at every reply level."""

import unittest

import numpy as np
from calls import RATE
from room_check import mixes


class RoomCheck(unittest.TestCase):
    def setUp(self):
        t = np.arange(2 * RATE) / RATE
        self.mic = (0.8 * np.cos(2 * np.pi * 600 * t)).astype("f")
        self.stereo = np.stack((self.mic, -self.mic), axis=1)
        self.reply = (0.4 * np.cos(2 * np.pi * 300 * t[:RATE])).astype("f")

    def test_matched_levels_and_no_clipping(self):
        cases = list(mixes(self.mic, self.stereo, self.reply, 1, [-12, 0]))
        self.assertEqual(len(cases), 3)
        np.testing.assert_array_equal(cases[0][4], self.mic)
        self.assertFalse(cases[0][5].any())
        self.assertLess(cases[-1][2], 1)
        for _, db, scale, event, mixed, target in cases[1:]:
            self.assertEqual(event, (RATE, 2 * RATE))
            self.assertFalse(target[:RATE].any())
            self.assertLessEqual(np.abs(mixed).max(), 0.98001)
            np.testing.assert_allclose(mixed - target, scale * self.mic, atol=2e-7)
            voice = np.sum(target[RATE:] ** 2)
            echo = np.sum((mixed[RATE:] - target[RATE:]) ** 2)
            self.assertAlmostEqual(10 * np.log10(voice / echo), db, places=4)

    def test_rejects_misaligned_or_missing_sources(self):
        mic, ref, reply = self.mic, self.stereo, self.reply
        for args in [
            (mic[:-1], ref, reply, 0, [-3]),
            (mic, ref, reply, 1.01, [-3]),
            (mic, ref, 0 * reply, 1, [-3]),
            (mic, 0 * ref, reply, 1, [-3]),
            (mic, ref, reply, 1, [np.nan]),
            (mic, ref, ref, 0, [-3]),
            (0 * mic, ref, reply, 1, [-3]),
        ]:
            with self.assertRaises(ValueError):
                list(mixes(*args))
