"""Fit a causal full-band AEC mask and a local speech detector on 48 kHz calls."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from extract import BANDS, CACHE, TRAINING, load, splits
from torch import nn
from torch.nn import functional as F

WIDTH = np.array([2] * 16 + [4] * 12 + [8] * 8 + [16] * 6 + [40] * 6)
CENTER = WIDTH.cumsum() - (WIDTH + 1) * 0.5


def blend_matrix():
    """Mean of the runtime's linearly interpolated gains in each band."""
    bins = np.arange(WIDTH.sum())
    cols = np.eye(BANDS)
    gains = np.stack([np.interp(bins, CENTER, c) for c in cols], axis=-1)
    return torch.tensor(
        np.add.reduceat(gains, WIDTH.cumsum() - WIDTH, axis=0) / WIDTH[:, None], dtype=torch.float32
    ).T.contiguous()


MIX = blend_matrix()


def recurrent(gru, x, restart):
    """Split only at actual reset boundaries and clear the affected states."""
    boundaries = (restart[:, 1:].any(0).nonzero().flatten() + 1).tolist()
    state = None
    outputs = []
    start = 0
    for end in [*boundaries, x.size(1)]:
        if start:
            state = state * (~restart[:, start]).view(1, -1, 1)
        output, state = gru(x[:, start:end], state)
        outputs.append(output)
        start = end
    return torch.cat(outputs, dim=1)


def past_embeddings(embedding, restart):
    """Last hop and average of the four before it. No audio crosses a reset."""
    padded = F.pad(embedding, (0, 0, 0, 0, 5, 0))
    reset = F.pad(restart, (5, 0))
    n = embedding.size(1)
    known = ~restart
    previous = known[..., None, None] * padded[:, 4 : 4 + n]
    history = torch.zeros_like(previous)
    for i in range(3, -1, -1):
        known = known & ~reset[:, i + 1 : i + 1 + n]
        history = history + known[..., None, None] * padded[:, i : i + n]
    return previous, history * 0.25


class Mask(nn.Module):
    """Matches dsp/echo/mask.rs including PyTorch GRU gate order and padding."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(24, 8)
        self.gru = nn.GRU(BANDS * 8, 128, batch_first=True)
        self.project = nn.Linear(128, BANDS * 8)
        self.local = nn.Linear(24 + 5 * 8 + 1, 32)
        self.head = nn.Linear(32, 1)
        self.activity = nn.Linear(128, 1)

    def forward(self, x, reset=None):
        valid = x[:, :, 0, 8] > 0
        # The Rust mask sleeps after the last echo partition has expired.
        restart = valid & ~F.pad(valid[:, :-1], (1, 0))
        if reset is not None:
            restart = restart | reset
        encoded = F.relu(self.encode(x))
        state = recurrent(self.gru, encoded.flatten(2), restart)
        speech = self.activity(state)
        context = self.project(state).reshape_as(encoded)
        sides = F.pad(encoded, (0, 0, 1, 1))
        previous, history = past_embeddings(encoded, restart)
        z = torch.cat(
            (
                x,
                context,
                sides[:, :, :-2],
                sides[:, :, 2:],
                previous,
                history,
                speech.sigmoid().unsqueeze(-1).expand(-1, -1, BANDS, -1),
            ),
            dim=-1,
        )
        return self.head(F.relu(self.local(z))).squeeze(-1), speech.squeeze(-1)

    @torch.no_grad()
    def load_packed(self, path):
        data = np.fromfile(path, dtype="<f4")
        if data.size != sum(p.numel() for p in self.parameters()) or not np.isfinite(data).all():
            raise ValueError("Invalid packed checkpoint")
        for p in self.parameters():
            block, data = data[: p.numel()], data[p.numel() :]
            p.copy_(torch.from_numpy(block.reshape(p.T.shape).T if p.ndim == 2 else block))

    @torch.no_grad()
    def export(self, path):
        flat = [(p.T if p.ndim == 2 else p).contiguous().view(-1) for p in self.parameters()]
        values = torch.cat(flat).cpu().numpy().astype("<f4")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite checkpoint")
        values.tofile(path)


def effective_mask(mask, activity, features):
    # Approximate the real bin gains with their band averages. High bands
    # preserve strong local components when the speech detector is active.
    activity = activity.unsqueeze(-1)
    g = mask.clamp_min(0.025) @ MIX
    g = g / (1 - 0.44 * activity * (1 - g))
    g = g * (1 - 0.82 * (1 - activity / 0.12).clamp_min(0).square())
    y, e = (10.0 ** (4 * features[..., 1:3])).unbind(-1)
    protect = (
        (features[..., 8] >= 1 / 3)
        * (1.0 - 0.94 * (1.0 - 5.0 * activity).clamp_min(0))
        * (0.1 * e / (y + 1e-9)).clamp_max(1)
    )
    return g + (1 - g) * protect


def mean(x, w):
    return (x * w).sum() / w.sum().clamp_min(1.0)


def objective(model, batch, flags, diagnostic=False):
    f = batch[..., :24]
    valid = f[:, :, 0, 8] > 0
    reset, applied = flags.unbind(-1)
    logits, vad = model(f, reset)
    raw = logits.sigmoid()
    s, n = batch[..., 24:26].exp2().unbind(-1)
    near, interference = s.sum(-1), n.sum(-1)
    peak = near.amax(1, keepdim=True).clamp_min(0.001)
    activity = ((near / peak + 1.0e-10).log10() + 3.5).clamp(0, 1)
    weight = valid * (0.3 + 0.7 * applied)
    bce = F.binary_cross_entropy_with_logits(vad, activity, reduction="none")
    talk = mean(bce, weight)
    target = (s / (s + n + 1e-9)).sqrt()

    def relative(energy):
        scale = energy.mean((1, 2), keepdim=True).clamp_min(1e-8)
        return (energy / scale + 1e-5).pow(0.25).clamp_max(3.0) * weight.unsqueeze(-1)

    w = relative(s + n)
    norm = w.sum().clamp_min(1.0)
    loss = mean((raw - target).square(), w)
    voice_weight = 0.65 * w + 0.55 * relative(s)
    missing = (voice_weight * F.relu(target - raw).square()).sum() / norm
    excess = (w * F.relu(raw - target).square()).sum() / norm
    # The cross term accounts for phase in the actual linear-filter error.
    # No target, reset flag or label enters the feature network as audio.
    g = effective_mask(raw, vad.sigmoid(), f)
    sn = batch[..., 26].clamp(-1, 1) * (s * n).sqrt()
    est = (s + n + 2 * sn).clamp_min(0) * g.square()
    dot = g * (s + sn)
    mse = (s + est - 2 * dot).clamp_min(0)
    active = (near > 0.00032 * peak) * weight
    quiet = (
        (near < 0.00001 * peak) & (interference > 0.0001 * interference.amax(1, keepdim=True))
    ) * weight
    ref = near + 0.0001 * peak
    floor = (1.0e-10 + 1.0e-6 * peak).unsqueeze(-1)
    mag = (s + floor).pow(0.25)
    wet = (est + floor).pow(0.25)
    phase = 2.0 * (mag * wet - (dot + floor) / (mag * wet)).clamp_min(0)
    phase_weight = 0.55 - 0.32 * torch.sigmoid(16 * (f[..., 8] - 0.225))
    spectrum = mean(
        ((mag - wet).square() + phase_weight * phase).sum(-1) / mag.square().sum(-1), active
    )
    error = mean(torch.log1p(mse.sum(-1) / ref), active)
    projection = mean(F.relu(0.98 - (s * g).sum(-1) / ref).square(), active)
    far = mean(torch.log1p(75 * est.sum(-1) / (interference + 1.0e-5)), quiet)
    terms = torch.stack([missing, excess, loss, spectrum, error, projection, far, talk])
    if not diagnostic:
        return terms, None
    # Development approximations for triage only. Compare finalist models
    # with the real streaming clock, interpolated gains and second denoiser.
    overlap = (
        (near > 0.001 * peak)
        & applied
        & (interference > 0.001 * interference.amax(1, keepdim=True))
    )
    far = (near < 0.00001 * interference) & applied

    def ratio(a, b, region):
        z = 10 * torch.log10(((a * region).sum(1) + 1e-14) / ((b * region).sum(1) + 1e-14))
        z[region.sum(1) < 16] = float("nan")
        return z

    coverage = overlap.sum(1)
    drop = 100 * ((dot.sum(-1) < 0.25 * near) & overlap).sum(1) / coverage
    metrics = torch.stack(
        [
            ratio(interference, est.sum(-1), far),
            ratio(near, mse.sum(-1), overlap),
            2 * ratio((s * g).sum(-1), near, overlap),
            drop,
            ratio(interference, (n * g * g).sum(-1), overlap),
        ],
        dim=1,
    )
    return terms, metrics


def minibatch(paths):
    rows = [load(p) for p in paths]
    bands, flags = zip(*rows, strict=True)
    b = torch.from_numpy(np.ascontiguousarray(np.stack(bands))).float()
    f = torch.from_numpy(np.stack(flags))
    return b, f


def train(args):
    cache = json.loads((args.features / "cache.json").read_text())
    if not CACHE.items() <= cache.items():
        raise ValueError(f"Incompatible feature cache in {args.features}")
    if min(args.epochs, args.batch, args.threads) < 1 or args.warmup < 0:
        raise ValueError("Check epoch, warmup, batch and thread counts")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = Mask()
    if args.initial:
        model.load_packed(args.initial)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)

    def files(split, n):
        result = sorted(args.features.glob(f"{split}-*.npz"))[:n]
        if len(result) != n or any(p.stem != f"{split}-{i:05}" for i, p in enumerate(result)):
            raise ValueError(f"Expected {n} cached {split} examples")
        return result

    dev = files("dev", args.dev)
    training = [p for k in TRAINING for p in files(k, getattr(args, k))]
    if not training or not dev:
        raise ValueError("Need both train and development caches")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["cache"] = cache
    (args.output / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(settings, flush=True)
    print("loss terms: missing, excess, mask, spectrum, error, voice, far, talk", flush=True)
    print(
        "diagnostics: residual reduction, SDR, speech gain, weak %, overlap reduction", flush=True
    )
    rng = np.random.default_rng(args.seed)
    t = time.monotonic()
    weights = torch.tensor(
        [0.0, 0.0, args.mask, args.spectrum, args.error, args.voice, args.far, args.talk],
        dtype=torch.float32,
    )
    bootstrap = torch.tensor([1.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.18])

    def epoch(paths, fit, mix):
        model.train(fit)
        if fit:
            paths = rng.permutation(paths)
        stats = []
        estimates = []
        coefs = mix * weights + (1 - mix) * bootstrap
        for i in range(0, len(paths), args.batch):
            b, f = minibatch(paths[i : i + args.batch])
            with torch.set_grad_enabled(fit):
                parts, metrics = objective(model, b, f, diagnostic=not fit)
                if fit:
                    opt.zero_grad(set_to_none=True)
                    (parts @ coefs).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                else:
                    estimates.append(metrics)
                stats.append(parts.detach())
            if fit and len(stats) % 64 == 0:
                print(
                    "step",
                    len(stats),
                    round(time.monotonic() - t, 1),
                    torch.stack(stats[-64:]).mean(0).numpy().round(5),
                    flush=True,
                )
        parts = torch.stack(stats).mean(0)
        if fit:
            print("train", parts.numpy().round(5), flush=True)
            return
        d = torch.cat(estimates).numpy()
        med = np.nanmedian(d, axis=0)
        med[3] = np.nanmean(d[:, 3])
        print(
            "dev",
            round(float(parts @ weights), 6),
            parts.numpy().round(5),
            med.round(3),
            flush=True,
        )
        return float(parts @ weights)

    epoch(dev, False, 1.0)
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        coef = 1.0 if not args.warmup else min(1.0, (ep - 1) / args.warmup)
        print(
            "epoch",
            ep,
            "learning rate",
            round(opt.param_groups[0]["lr"], 8),
            round(time.monotonic() - t),
            round(time.process_time(), 2),
            flush=True,
        )
        epoch(training, True, coef)
        model.export(args.output / f"epoch-{ep:02}.f32")
        score = epoch(dev, False, 1.0)
        if score < best:
            best = score
            model.export(args.output / "best.f32")
        for g in opt.param_groups:
            g["lr"] = args.lr * (
                0.1
                + 0.9 * (0.5 + 0.5 * math.cos(math.pi * max(0.0, ep / args.epochs - 0.15) / 0.85))
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--initial", type=Path)
    splits(p)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=4837)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument(
        "--warmup",
        type=int,
        default=7,
        help="Epochs to transition from the mask loss to the full objective",
    )
    p.add_argument("--lr", type=float, default=0.0015)
    weights = {
        "mask": 0.95,
        "spectrum": 0.04,
        "error": 0.024,
        "voice": 0.20,
        "far": 0.027,
        "talk": 0.22,
    }
    for name, value in weights.items():
        p.add_argument(f"--{name}", type=float, default=value)
    train(p.parse_args())
