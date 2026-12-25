"""Reproduce Rust test vectors for both PyTorch networks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from calls import HOP
from train import Mask


def fixed_sequence():
    """Compute the 24 features independently on a known sequence of spectra."""
    widths = np.array([2] * 16 + [4] * 12 + [8] * 8 + [16] * 6 + [40] * 6)
    starts = widths.cumsum() - widths
    k = np.arange(HOP)

    def bands(x):
        return np.add.reduceat(x, starts, axis=-1)

    def log(x):
        return 0.25 * np.log10(x + 1e-10)

    def spectrum(seed, t):
        re = (17 * k + 13 * t + 5 * seed) % 59 - 20
        im = (19 * k + 31 * t + 7 * seed) % 53 - 27
        scale = {1: 1.0, 2: 0.25, 3: 16.0 if t >= 27 else 0.025}[seed]
        return scale * (re / 32.0 + 1j * im / 64.0) / (1 + k)

    cross = smooth = fast = slow = envelope = peak = 0.0
    sequence = []
    floor = widths**2 * 1e-15
    for t in range(32):
        x, y, e = (spectrum(seed, t) for seed in (1, 2, 3))
        m = y + e
        powers = bands(np.abs([x, y, e, m]) ** 2)
        mean = powers / widths
        px, py, pe, pm = powers
        x_m = x.conj() * m
        y_e = y.conj() * e
        cross = 0.92 * cross + 0.08 * np.array([x_m, x.conj() * e, y_e])
        smooth = 0.92 * smooth + 0.08 * powers
        fast = 0.88 * fast + 0.12 * mean[[3, 0]]
        slow = 0.986 * slow + 0.014 * mean[[0, 2, 3]]
        envelope = 0.94 * envelope + 0.06 * mean[:3]
        peak = np.maximum(0.8 * peak, mean[0])
        lx, ly, le, lm = log(mean)
        wide = log(powers.sum(1) / HOP)
        ex, ey, ee = log(envelope)
        sx, se, sm = log(slow)
        values = [
            lx,
            ly,
            le,
            lm,
            le - ly,
            le - lx,
            lm - le,
            bands(y_e.real) / np.sqrt(py * pe + floor),
            (starts + (widths - 1) / 2) / HOP,
            np.abs(bands(x_m)) / np.sqrt(px * pm + floor),
            log(peak),
            ey - ex,
            ee - ey,
            lm - log(peak),
            *(bands(np.abs(cross)) / np.sqrt(smooth[[0, 0, 1]] * smooth[[3, 2, 2]] + floor)),
            lx - wide[0],
            lm - wide[3],
            le - wide[2],
            lm - lx - (sm - sx),
            le - log(peak) - (se - sx),
            lm - log(fast[0]),
            lx - log(fast[1]),
        ]
        sequence.append(np.stack(values, axis=-1))
    return torch.from_numpy(np.stack(sequence)).float().unsqueeze(0)


@torch.no_grad()
def reference(model, path):
    model.load_packed(path)
    logits, vad = model.eval()(fixed_sequence())
    gain = logits[0, -1].sigmoid().clamp_min(0.025)
    return [float(vad[0, -1].sigmoid()), *gain[[0, 7, 18, 31, 42, 47]].tolist()]


@torch.no_grad()
def levels_reference(path):
    """Output levels with four, two and zero committed future frames."""
    from levels import CONTEXT, features
    from train_levels import Level, inputs

    network = Level().eval()
    network.load_packed(path)
    t = np.arange(20 + CONTEXT)
    k = np.arange(HOP + 1)
    re = ((17 * k[None] + 13 * t[:, None]) % 59 - 20) / 32
    im = ((19 * k[None] + 31 * t[:, None]) % 53 - 27) / 64
    dry = ((re + 1j * im) / (k + 1)).astype("complex64")
    wet = ((dry * 0.075 + dry.conj() * 0.02) * (1 + t[:, None] % 8)).astype("complex64")
    enabled = (t != 8) & (t != 9)
    info = np.column_stack(
        (np.ones_like(t), 1e-5 * (1 + t), np.where(enabled, t % 7 / 6, -1), 0.6 * enabled)
    ).astype("f")
    bands = (((np.arange(48)[None] + t[:, None]) % 16 / 16) * enabled[:, None]).astype("f")
    data = features(dry, wet, info, bands, np.full(len(t), CONTEXT))
    x = torch.from_numpy(data[None])
    return [
        network(inputs(x, budget))[0, [4, 8, 11, 16, 19]].tolist() for budget in (CONTEXT, 2, 0)
    ]


def show(values):
    print(", ".join(str(np.float32(x)) for x in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    show(reference(Mask(), args.checkpoint))
    if args.recovery:
        print(hashlib.sha256(args.recovery.read_bytes()).hexdigest())
        for row in levels_reference(args.recovery):
            show(row)
