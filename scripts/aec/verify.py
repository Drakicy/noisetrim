"""Reconstruct the Rust output independently from its denoised spectra."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from benchmark import replay, test_binary
from levels import CONTEXT, FRAMES, RATE, decode, features, presentation, scenario, waveform_halves
from train_levels import Level, inputs


@torch.no_grad()
def verify(args, network, i):
    split = ("group", "device", "chat", "rooms")[i % 4]
    case = scenario(args.data, split, i)
    batch = i % (CONTEXT + 1) + 1
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        mic, ref = folder / "mic.wav", folder / "ref.wav"
        sf.write(mic, case.mic, RATE, subtype="FLOAT")
        sf.write(ref, case.playback, RATE, subtype="FLOAT")
        base = replay(args.runner, folder, mic, ref, batch, args.checkpoint, spectra=True)
        before, after, info, bands, limit, undo = decode(folder / "stages.wav.spectra")
        data = features(before, after, info, bands, limit)
        gain = network(inputs(torch.from_numpy(data[None]), CONTEXT))[0].numpy()
        now, previous = waveform_halves(after, undo)

        def weighted(start, waveform):
            return gain[start : start + FRAMES, None] * waveform

        y = weighted(CONTEXT + 1, now) + weighted(CONTEXT, previous)
        expected = presentation(y.reshape(-1), base[:, 1])
        actual = replay(args.runner, folder, mic, ref, batch, args.checkpoint, args.recovery)
        np.testing.assert_array_equal(actual[:, :2], base[:, :2])
        np.testing.assert_allclose(actual[:, 2], expected, atol=1e-4, rtol=0)
        error = np.max(abs(actual[:, 2] - expected))
        valid = (data[:, 0] >= 0).sum()
        print(
            f"{split} {i}, {batch * 10} ms packets, {valid} active hops, peak error {error:.3g}",
            flush=True,
        )
        return error, valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use a positive call count")
    torch.set_num_threads(1)
    args.runner = args.runner.resolve() if args.runner else test_binary()
    model = Level().eval()
    model.load_packed(
        args.recovery or Path(__file__).resolve().parents[2] / "src/dsp/echo/recovery.f32"
    )
    errors, active = zip(*(verify(args, model, i) for i in range(args.count)), strict=True)
    if not sum(active):
        raise RuntimeError("The controller did not run on any call")
    print(f"{sum(active)} active hops, worst sample error {max(errors):.3g}")
