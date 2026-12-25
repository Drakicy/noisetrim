"""Collect 48 kHz speech recovery features and waveform labels after echo cancellation."""

import argparse
import concurrent.futures
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import replay, test_binary
from calls import HOP, LENGTH, RATE, Call, device_chat, generate, level
from group import group_call
from scipy import fft, signal

BANDS = 48
FFT = 2 * HOP
WINDOW = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(FFT) + 0.5) / FFT) ** 2).astype("f")
WIDTH = np.array([2] * 16 + [4] * 12 + [8] * 8 + [16] * 6 + [40] * 6)
LO = WIDTH.cumsum() - WIDTH
FRAMES = LENGTH // HOP
# DPDFNet delays its input spectrum by four frames, then overlap-add costs one.
CONTEXT = 4
TOTAL = FRAMES + 2 * CONTEXT + 1
TRAIN = {"train": 384, "field": 256, "stereo": 192, "reply": 192, "noise": 128}
DEV = {"group": 64, "device": 64, "chat": 96, "crowd": 32, "rooms": 72}


def noisy(call, i, split):
    """Include background noise and keypresses during active playback."""
    rng = np.random.default_rng([7804, i, int(split == "dev")])
    n = len(call.mic)
    noise = signal.lfilter([1], [1, -rng.uniform(0.4, 0.99)], rng.standard_normal(n))
    impulses = np.zeros(n)
    impulses[rng.integers(0, n, rng.integers(10, 45))] = rng.uniform(0.5, 1.5)
    ir = rng.standard_normal(3200) * np.exp(-np.arange(3200) / 320)
    clicks = signal.fftconvolve(impulses, ir)[:n]
    m = call.mic + level(noise, rng.uniform(-54, -33)) + level(clicks, rng.uniform(-64, -39))
    return Call(
        m.clip(-1, 1).astype("f"),
        call.playback,
        call.target,
        call.kind,
        call.batch,
        call.event,
    )


def presentation(out, dry):
    """Match the first-hop fade and zero-dB gain limiter for parity checks."""
    ramp = np.arange(1, HOP + 1, dtype="f") / HOP
    out[:HOP] = dry[:HOP] + ramp * (out[:HOP] - dry[:HOP])
    ceiling = np.float32(0.8912509)
    if np.max(abs(out)) <= ceiling:
        return out
    previous = 1.0
    for frame in out.reshape(-1, HOP):
        limit = min(ceiling / max(np.max(abs(frame)), 1e-12), 1.0)
        if limit < previous:
            bounds = np.minimum.accumulate(np.minimum(ceiling / (abs(frame) + 1e-20), previous))
            gain, step = previous, 0.0
            for j in reversed(range(HOP)):
                if bounds[j] < gain:
                    gain = bounds[j]
                    step = (previous - gain) / max(1, min(96, j))
                frame[j] *= gain
                gain = min(gain + step, previous)
            previous = limit
        elif previous < 1:
            end = min(previous + 0.1 * (1.0 - previous), limit)
            frame *= previous + ramp * (end - previous)
            previous = end
    return out


def decode(path):
    """Match the two halves of each synthesis window to their actual input."""
    stride = 6 + BANDS + 2 * (FFT + 2)
    rows = np.fromfile(path, dtype="<f4").reshape(-1, stride)[:TOTAL]
    if len(rows) < TOTAL or not np.isfinite(rows).all():
        raise ValueError(f"Truncated or nonfinite spectral trace in {path}")
    extra, advance = rows[:, :2].T
    # Training uses the 50 ms pipeline with 0 to 4 confirmed future frames.
    # AEC-only configurations never run this stage.
    if np.any(extra != 0) or not np.isin(advance, np.arange(CONTEXT + 1)).all():
        raise ValueError("This cache expects playback batches up to 50 ms")
    t = np.arange(len(rows))
    j = np.maximum(0, t - CONTEXT)
    info = rows[j, 2:6].copy()
    info[t < CONTEXT, 2] = -1  # no speech evidence before the first spectrum
    bands = rows[j, 6 : 6 + BANDS]
    offset = 6 + BANDS + FFT + 2
    before = rows[j, 6 + BANDS : offset].copy().view("<c8")
    after = rows[:, offset:].copy().view("<c8")
    gain = rows[:FRAMES, 2]
    if (gain <= 0).any():
        raise ValueError("Invalid input normalization")
    return before, after, info, bands, CONTEXT - advance, gain


def features(before, after, info, gains, available):
    """Current and past observations only. Training adds the committed context."""

    def dot(u, v):
        v = u[:, :-1].real * v[:, :-1].real + u[:, :-1].imag * v[:, :-1].imag
        return np.add.reduceat(v, LO, axis=1)

    def log_power(x):
        return np.log10(x + 1e-10) * 0.25

    gain, mic, speech, quality = info.T
    valid = speech >= 0
    p = np.maximum(0, speech)

    def avg(v):
        return signal.lfilter([0.15], [1, -0.85], v * valid).astype("f")

    x, y = dot(before, before), dot(after, after)
    px, py = x.sum(axis=1), y.sum(axis=1)
    cross = dot(before, after).sum(axis=1)
    pre, post = log_power(px / HOP), log_power(py / HOP)
    delta = post - pre
    corr = cross / np.sqrt(px * py + 1e-14)
    projection = (cross / (py + 1e-6)).clip(0, 4)
    activity = avg(p)
    timbre = (gains * y).sum(axis=1) / (py + 1e-9)
    voiced = (gains * x).sum(axis=1) / (px + 1e-9)
    return np.column_stack(
        (
            speech,
            activity,
            quality,
            pre,
            post,
            delta,
            corr,
            projection * 0.5,
            timbre,
            voiced,
            log_power(mic * gain * gain * HOP) - pre,
            avg(delta),
            avg(corr),
            avg(timbre),
            avg(projection) * 0.5,
            p - activity,
            pre - avg(pre),
            post - avg(post),
            available,
        )
    ).astype("f")


def waveform_halves(after, gain):
    """Output at unity strength before the first-hop transition and output limiter."""
    frames = fft.irfft(after, axis=1) * WINDOW
    now = frames[CONTEXT + 1 : CONTEXT + 1 + FRAMES, :HOP] / gain[:, None]
    previous = frames[CONTEXT : CONTEXT + FRAMES, HOP:] / gain[:, None]
    return now, previous


def moments(target, mic, event, now, previous):
    """Store all dot products needed to score time-varying gains exactly.

    A sample is the sum of two adjacent windows. Their cross term matters.
    The clean source and its event boundaries appear only in these labels.
    """
    speech = target.reshape(FRAMES, HOP)
    interference = (mic - target).reshape(FRAMES, HOP)
    v = np.stack((speech, interference, now, previous), axis=1).astype("d")
    transpose = v.transpose(0, 2, 1)
    gram = (v @ transpose) / HOP
    region = np.zeros_like(target)
    if event:
        region[slice(*event)] = 1
    reply = (v[:, :2] @ (transpose * region.reshape(FRAMES, HOP, 1))) / HOP
    return np.concatenate((gram.reshape(FRAMES, 16), reply.reshape(FRAMES, 8)), axis=1).astype("f")


def scenario(root, split, i):
    if split == "group":
        return group_call(root, i, "dev")
    if split == "device":
        return device_chat(root, i)
    if split == "chat":
        return generate(root, "dev", 4 * i)
    if split == "rooms":
        return generate(root, "dev", i + i // 3 + 1)
    if split == "stereo":
        return group_call(root, i, "train")
    if split == "crowd":
        return noisy(group_call(root, i, "dev"), i, "dev")
    if split == "noise":
        return noisy(generate(root, "train", i), i, "train")
    if split not in TRAIN:
        raise ValueError(f"Unknown training split {split}")
    return generate(root, split, i)


def extract(args, split, i):
    path = args.output / f"{split}-{i:05}.npz"
    if path.exists():
        return
    call = scenario(args.data, split, i + args.offset if split in TRAIN else i)
    with tempfile.TemporaryDirectory(dir=args.output) as d:
        folder = Path(d)
        mic, ref = folder / "mic.wav", folder / "ref.wav"
        sf.write(mic, call.mic, RATE, subtype="FLOAT")
        sf.write(ref, call.playback, RATE, subtype="FLOAT")
        stages = replay(args.runner, folder, mic, ref, call.batch, args.checkpoint, spectra=True)
        before, after, info, gains, available, undo = decode(folder / "stages.wav.spectra")
        f = features(before, after, info, gains, available)
        now, previous = waveform_halves(after, undo)
        target = signal.sosfilt(signal.butter(2, 80, "high", fs=RATE, output="sos"), call.target)
        gram = moments(target, stages[:, 0], call.event, now, previous)
        if not (np.isfinite(gram).all() and np.isfinite(f).all()):
            raise ValueError(f"Nonfinite training data for {path.name}")
        # A misaligned label can otherwise train the gain in the wrong direction.
        output = presentation((now + previous).reshape(-1), stages[:, 1])
        np.testing.assert_allclose(stages[:, 2], output, atol=1e-4, rtol=0)
        np.savez(folder / "cache.npz", features=f, moments=gram)
        (folder / "cache.npz").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path, help="Frozen AEC speech and mask checkpoint")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--scale", type=int, default=2, help="Multiply the training counts only")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Cap each split for smoke tests")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (
        min(args.scale, args.workers) < 1
        or args.offset < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Expected positive counts and a nonnegative offset")
    args.runner = args.runner.resolve() if args.runner else test_binary()
    counts = {**DEV, **{k: v * args.scale for k, v in TRAIN.items()}}
    if args.limit:
        counts = {k: min(v, args.limit) for k, v in counts.items()}
    manifest = {
        "format": 1,
        "rate": RATE,
        "offset": args.offset,
        "counts": counts,
        "mask": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output / "levels.json"
    if meta.exists():
        if json.loads(meta.read_text()) != manifest:
            parser.error("The extraction settings have changed. Use a new directory.")
    elif any(args.output.glob("*.npz")):
        parser.error("The output directory contains an unversioned cache.")
    else:
        meta.write_text(json.dumps(manifest, indent=2) + "\n")
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for name, count in counts.items():
            jobs = [pool.submit(extract, args, name, i) for i in range(count)]
            for j, result in enumerate(jobs, 1):
                result.result()
                if j % 64 == 0 or j == count:
                    print(name, j, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
