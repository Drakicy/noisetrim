"""Small regressions for optional receiver-side chat scoring."""

import ctypes.util
import unittest
from unittest.mock import patch

import numpy as np
from benchmark import joined_call
from calls import HOP, RATE, Call
from recognition import loss_trace, uplink
from scipy import signal


class Uplink(unittest.TestCase):
    def test_join_keeps_exact_audio_and_packet_phase_for_word_scoring(self):
        x = np.arange(8 * RATE, dtype="f") / (8 * RATE)
        region = 3 * RATE, 3 * RATE + 21073
        for hops in (1, 3, 5, 6):
            original = Call(x, x / 2, x / 3, "recorded", hops, region)
            first = joined_call(original)
            self.assertEqual(first.event, (30 * HOP, 30 * HOP + 21073))
            for role in ("mic", "playback", "target"):
                a, b = getattr(original, role), getattr(first, role)
                self.assertEqual((len(a) - len(b)) % (hops * HOP), 0)
                np.testing.assert_array_equal(a[slice(*region)], b[slice(*first.event)])
        with self.assertRaises(ValueError):
            joined_call(first)

    def test_packet_losses_stay_paired_across_levels_in_the_same_room(self):
        for suite in ("brief", "recorded-replies"):
            self.assertEqual(loss_trace(suite, 42), loss_trace(suite, 43))
            self.assertNotEqual(loss_trace(suite, 43), loss_trace(suite, 44))
        for suite in ("chat", "group"):
            self.assertEqual(loss_trace(suite, 43), 43)

    def test_loss_trace_ignores_pcm_and_includes_the_last_packet(self):
        decisions = []

        def observe(x, kbps, loss, *, align):
            self.assertTrue(align)
            self.assertEqual(kbps, 48)
            self.assertEqual(len(x), len(loss) * 2 * HOP)
            decisions.append(loss.copy())
            return x

        x = np.arange(8 * RATE + 1, dtype="f") / RATE
        with patch("group.receive", side_effect=observe):
            y = uplink(x, 58, "opus-loss")
            uplink(-0.02 * x, 58, "opus-loss")
            uplink(x, 59, "opus-loss")
            uplink(x, 58, "opus")
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(y, np.minimum(x, 1))
        self.assertEqual(len(decisions[0]), 401)
        self.assertTrue(np.any(decisions[0]))
        np.testing.assert_array_equal(decisions[0], decisions[1])
        self.assertFalse(np.array_equal(decisions[0], decisions[2]))
        self.assertFalse(np.any(decisions[3]))

    @unittest.skipUnless(ctypes.util.find_library("opus"), "shared libopus unavailable")
    def test_receiver_keeps_the_last_sound_on_the_correct_timeline(self):
        from group import receive

        rng = np.random.default_rng(42)
        x = rng.standard_normal(RATE).astype("f") * 0.06
        plain = receive(x, 48, np.zeros(50, dtype=bool))
        aligned = uplink(x, 31, "opus")

        def lag(y):
            return np.argmax(signal.correlate(y, x, method="fft")) - len(x) + 1

        self.assertGreater(lag(plain), 0)
        self.assertEqual(lag(aligned), 0)
        np.testing.assert_array_equal(aligned[: -lag(plain)], plain[lag(plain) :])
        self.assertGreater(float(np.max(abs(aligned[-100:]))), 0.003)
        self.assertEqual(uplink(x[:-37], 31, "opus-loss").shape, (len(x) - 37,))

    def test_rejects_an_unknown_transport(self):
        with self.assertRaises(ValueError):
            uplink(np.zeros(RATE), 7, "unknown")


if __name__ == "__main__":
    unittest.main()
