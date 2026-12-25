"""Small training checks. The network tests are optional for playback-only users."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from extract import BANDS, COLUMNS, FRAMES, init_cache, load, playback_batch, store


class FeatureCache(unittest.TestCase):
    def test_silent_powers_and_restart_flags_survive_storage(self):
        rows = np.zeros((FRAMES, 2 + BANDS * COLUMNS), dtype="f")
        rows[26, 0] = 1
        rows[27:, 1] = 1
        rows[26, 2:6] = [1, 2, 3, 4]
        rows[26, 26:29] = [0.25, 16, -0.5]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train-00000.npz"
            store(path, rows)
            data, flags = load(path)
            self.assertTrue(np.isfinite(data).all())
            self.assertEqual(flags.dtype, bool)
            np.testing.assert_array_equal(flags, rows[:, :2])
            np.testing.assert_array_equal(data[26, 0, :4], [1, 2, 3, 4])
            np.testing.assert_array_equal(data[26, 0, 24:], [-2, 4, -0.5])

    def test_cache_rejects_mixed_feedback_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            teacher = directory / "teacher.f32"
            teacher.write_bytes(b"first")
            init_cache(directory, teacher)
            init_cache(directory, teacher)
            with self.assertRaises(ValueError):
                init_cache(directory, None)
            with self.assertRaises(ValueError):
                init_cache(directory, teacher, clocked=True)
            with self.assertRaises(ValueError):
                init_cache(directory, teacher, offset=8192)
            teacher.write_bytes(b"second")
            with self.assertRaises(ValueError):
                init_cache(directory, teacher)

    def test_device_packet_sizes_are_deterministic(self):
        for split in ("field", "reply"):
            sizes = [playback_batch(split, i, None) for i in range(256)]
            self.assertEqual(set(sizes), set(range(1, 7)))
            self.assertEqual(sizes, [playback_batch(split, i, None) for i in range(256)])


@unittest.skipUnless(importlib.util.find_spec("torch"), "training requires PyTorch")
class CausalMask(unittest.TestCase):
    def setUp(self):
        import torch
        from train import Mask

        torch.set_num_threads(1)
        torch.manual_seed(653)
        self.model = Mask().eval()
        self.x = torch.randn(2, 36, BANDS, 24)
        self.x[..., 8] = 0.1

    def test_no_future_samples_and_no_state_after_reset(self):
        import torch

        reset = torch.zeros(self.x.shape[:2], dtype=torch.bool)
        reset[0, 12] = True
        self.x[1, 8:17] = 0
        with torch.no_grad():
            combined = self.model(self.x, reset)
            # Delay changes may reset a running filter on an active frame.
            # A playback gap restarts only the affected sequence as well.
            for i, index in enumerate([12, 17]):
                separate = self.model(self.x[i : i + 1, index:])
                for full, fresh in zip(combined, separate, strict=True):
                    torch.testing.assert_close(full[i, index:], fresh[0], atol=1e-6, rtol=0)
            prefix = self.model(self.x[:, :25], reset[:, :25])
            for full, partial in zip(combined, prefix, strict=True):
                torch.testing.assert_close(full[:, :25], partial, atol=1e-6, rtol=0)

    def test_checkpoint_roundtrip_and_input_validation(self):
        import torch
        from train import Mask

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.f32"
            self.model.export(path)
            fresh = Mask()
            fresh.load_packed(path)
            for x, y in zip(self.model.parameters(), fresh.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
            raw = np.fromfile(path, dtype="<f4")
            raw[0] = np.nan
            raw.tofile(path)
            with self.assertRaises(ValueError):
                fresh.load_packed(path)
            raw[1:].tofile(path)
            with self.assertRaises(ValueError):
                fresh.load_packed(path)

    def test_silence_and_one_quiet_syllable_have_finite_gradients(self):
        import torch
        from train import objective

        data = torch.zeros(2, 36, BANDS, COLUMNS)
        flags = torch.zeros(2, 36, 2, dtype=torch.bool)
        data[..., 24:26] = -46.5
        data[1, :, :, :24] = self.x[1]
        data[1, 6:8, :, 24] = -22
        data[1, :, :, 25] = -10
        flags[1, :, 1] = True
        parts, _ = objective(self.model, data, flags)
        parts.sum().backward()
        self.assertTrue(torch.isfinite(parts).all())
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
