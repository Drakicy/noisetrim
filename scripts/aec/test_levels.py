"""Waveform, timing and safety checks for the optional denoiser gain."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from levels import BANDS, CONTEXT, FFT, FRAMES, HOP, LENGTH, TOTAL, decode, moments


class Timing(unittest.TestCase):
    def test_spectral_trace_uses_only_available_frames(self):
        rows = np.zeros((TOTAL, 6 + BANDS + 2 * (FFT + 2)), dtype="<f4")
        rows[:, 2] = np.arange(1, TOTAL + 1)
        rows[:, 4] = 0.3
        rows[:, 6 + BANDS] = np.arange(TOTAL)
        rows[7:12, 1] = 3
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "trace"
            rows.tofile(dest)
            before, _, info, _, available, undo = decode(dest)
            self.assertTrue((info[:4, 2] < 0).all())
            self.assertTrue((info[4:, 2] > 0).all())
            np.testing.assert_equal(before[4:, 0].real, np.arange(TOTAL - 4))
            np.testing.assert_equal(available[5:13], [4, 4, 1, 1, 1, 1, 1, 4])
            np.testing.assert_equal(undo, np.arange(1, FRAMES + 1))
            rows[20, 1] = 5
            rows.tofile(dest)
            with self.assertRaisesRegex(ValueError, "50 ms"):
                decode(dest)


@unittest.skipUnless(importlib.util.find_spec("torch"), "training requires PyTorch")
class Recovery(unittest.TestCase):
    def setUp(self):
        import torch
        from train_levels import Level

        torch.set_num_threads(1)
        torch.manual_seed(906)
        self.model = Level().eval()

    def test_context_never_sees_unconfirmed_spectra(self):
        import torch
        from train_levels import inputs

        data = torch.rand(2, 40, 19)
        data[..., 18] = CONTEXT
        data[:, 11, 18] = 1
        for budget in range(CONTEXT + 1):
            base = inputs(data, budget)
            changed = data.clone()
            changed[:, 12 + min(budget, 1) :, :18] = 0
            new = inputs(changed, budget)
            self.assertTrue(torch.equal(base[:, 11], new[:, 11]))
            # Check both the conditioning features and the causal network.
            changed = data.clone()
            changed[:, 19 + budget :, :18] = 0
            with torch.no_grad():
                a = self.model(base)
                b = self.model(inputs(changed, budget))
            self.assertTrue(torch.equal(a[:, :19], b[:, :19]))

    def test_gain_has_bounds_and_disables_without_echo(self):
        import torch

        x = torch.randn(8, 80, 25)
        x[..., 0] = torch.rand(8, 80)
        x[:, 20:30, 0] = -1
        with torch.no_grad():
            gains = self.model(x)
        self.assertTrue(torch.equal(gains[:, 20:30], torch.ones(8, 10)))
        self.assertGreaterEqual(float(gains.min()), 0.2699)
        self.assertLessEqual(float(gains.max()), 4.0)
        self.assertTrue((gains[x[..., 7] > 0.1] <= 1).all())

    def test_cached_dot_products_match_direct_overlap_add(self):
        import torch
        from train_levels import products

        rng = np.random.default_rng(42)
        s, e, a, b = rng.normal(size=(4, LENGTH)) * 0.04
        event = (7011, 37049)
        terms = moments(s, s + e, event, a.reshape(-1, HOP), b.reshape(-1, HOP))
        scale = rng.uniform(0.25, 4, TOTAL)
        powers, turn = products(torch.from_numpy(terms[None]), torch.from_numpy(scale[None]))
        output = a * np.repeat(scale[5 : 5 + FRAMES], HOP) + b * np.repeat(
            scale[4 : 4 + FRAMES], HOP
        )
        truth = np.stack((s * s, e * e, s * e, s * output, e * output, output * output), axis=-1)
        np.testing.assert_allclose(powers[0], truth.reshape(FRAMES, HOP, 6).mean(1), atol=5e-9)
        np.testing.assert_allclose(turn[0].sum(0), truth[slice(*event), :5].sum(0) / HOP, atol=5e-9)

    def test_recovery_checkpoint_round_trip(self):
        import torch
        from train_levels import Level

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "level.f32"
            self.model.export(path)
            model = Level()
            model.load_packed(path)
            for x, y in zip(self.model.parameters(), model.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
            z = np.fromfile(path, dtype="<f4")
            z[2] = np.inf
            z.tofile(path)
            with self.assertRaises(ValueError):
                model.load_packed(path)


if __name__ == "__main__":
    unittest.main()
