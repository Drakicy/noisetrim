"""Known gain, detector state, silence, and exact 48 kHz frame boundaries."""

import importlib.util
import unittest

import numpy as np
from activation import FRAME, HANGOVER, detectors, evaluate, level_gate, score
from calls import RATE


class VoiceActivation(unittest.TestCase):
    def test_detector_has_a_causal_release(self):
        power = np.zeros(2 * HANGOVER + 7)
        power[[2, 4]] = 0.1
        opened = level_gate(power, -45)
        np.testing.assert_array_equal(np.flatnonzero(opened), np.arange(2, 5 + HANGOVER))
        np.testing.assert_array_equal(np.flatnonzero(level_gate(power, -45, 0)), [2, 4])
        with self.assertRaises(ValueError):
            level_gate(power, -45, -1)

    def test_actual_frame_size_and_a_partial_packet(self):
        self.assertEqual(RATE, 48_000)
        self.assertEqual(FRAME, 960)
        samples = np.pad(np.full(FRAME, 0.005), (FRAME, 13))
        result = detectors(samples)
        self.assertEqual(set(result), {"rms-54", "rms-45", "rms-36"})
        self.assertTrue(result["rms-54"][FRAME:].all())
        self.assertFalse(result["rms-54"][:FRAME].any())
        self.assertEqual(len(result["rms-54"]), len(samples))
        self.assertFalse(result["rms-45"].any())
        with self.assertRaises(ValueError):
            detectors(np.array([[np.inf]]))

    def test_signed_reply_and_echo_are_scored_independently(self):
        voice = np.ones(20) * 0.05
        both = 0.25 * voice
        yes = np.ones(20, bool)
        no = ~yes
        half = np.arange(20) < 10
        result = score(voice, voice + both, both - voice, yes, half, half, no)
        self.assertAlmostEqual(result["open_without_reply_pct"], 0)
        self.assertAlmostEqual(result["ungated_gain_db"], 0)
        self.assertAlmostEqual(result["gated_gain_db"], 20 * np.log10(0.5))
        self.assertAlmostEqual(result["clean_pass_pct"], 100)
        self.assertAlmostEqual(result["pass_pct"], 50)
        self.assertEqual(score(voice, both, both, yes, no, no, yes)["gated_gain_db"], -100)
        with self.assertRaises(ValueError):
            score(voice, both, both, yes, no[:-1], no, yes)

    def test_measures_after_full_replay_so_prior_echo_can_trigger(self):
        voice = np.zeros(4 * FRAME)
        voice[2 * FRAME :] = 0.001
        echo = np.zeros_like(voice)
        echo[FRAME : 2 * FRAME] = 0.1

        def stages(x):
            return np.column_stack([x, x, x - echo])

        paths = [stages(echo + voice), stages(echo - voice), stages(echo)]
        regions = {"reply": slice(2 * FRAME, None), "onset": slice(2 * FRAME, 3 * FRAME)}
        rows = list(evaluate(voice, paths, regions))
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertEqual(row["clean_pass_pct"], 0)
            self.assertAlmostEqual(row["ungated_gain_db"], 0)
            if row["stage"] == "aec":
                self.assertAlmostEqual(row["open_without_reply_pct"], 100)
                self.assertAlmostEqual(row["pass_pct"], 100)
            else:
                self.assertAlmostEqual(row["pass_pct"], 0)
                self.assertEqual(row["open_without_reply_pct"], 0)
                self.assertEqual(row["gated_gain_db"], -100)

    @unittest.skipUnless(importlib.util.find_spec("webrtcvad"), "Optional WebRTC voice detector")
    def test_webrtc_is_reset_for_the_control(self):
        samples = np.random.default_rng(42).standard_normal(RATE + 3) * 0.1
        self.assertTrue(detectors(samples, webrtc=True)["webrtc2"].any())
        self.assertFalse(detectors(np.zeros_like(samples), webrtc=True)["webrtc2"].any())


if __name__ == "__main__":
    unittest.main()
