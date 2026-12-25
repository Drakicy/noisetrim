"""Fit a causal, bounded gain on the DPDFNet output with the echo model frozen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from levels import CONTEXT, DEV, FRAMES, RATE, TOTAL, TRAIN
from torch import nn
from torch.nn import functional as F


def inputs(data, budget):
    """Match the amount of *already committed* context at the output instant."""
    p, avg, quality, pre, post, delta, corr, projection, band, voiced = data[..., :10].unbind(-1)
    available = data[..., 18].clamp(max=budget)
    base = torch.stack((p.clamp_min(0), quality, voiced, pre), dim=-1)
    last = base
    combined = torch.zeros_like(last)
    peak = torch.zeros_like(p)
    for i in range(1, CONTEXT + 1):
        next_frame = F.pad(base[:, i:], (0, 0, 0, i))
        last = torch.where((available >= i).unsqueeze(-1), next_frame, last)
        combined += last / CONTEXT
        peak = torch.maximum(peak, last[..., 0])
    speech, q, local, level = combined.unbind(-1)
    return torch.stack(
        (
            p,
            speech,
            avg,
            peak,
            quality,
            pre,
            post,
            delta,
            corr,
            projection,
            band,
            local,
            voiced,
            *data[..., 10:18].unbind(-1),
            speech - p.clamp_min(0),
            q - quality,
            level - pre,
            available / CONTEXT,
        ),
        dim=-1,
    )


def smooth(x):
    """Keep the same causal four-tap smoother as Rust, including inactive hops."""
    p = F.pad(x, (3, 0))
    return 0.50 * x + 0.28 * p[:, 2:-1] + 0.15 * p[:, 1:-2] + 0.07 * p[:, :-3]


class Level(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(25, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 3)
        )

    def forward(self, x):
        p, future, recent = x[..., :3].unbind(-1)
        valid = p >= 0
        support = (0.55 * p + 0.30 * future + 0.15 * recent).clamp(0, 1)
        likely = (2.15 * support - 0.22).clamp(0, 1) * valid
        strong = (3.4 * support - 1.65).clamp(0, 1) * valid
        delta, corr, projection = x[..., 7:10].unbind(-1)
        agreement = (2 * corr - 0.5).clamp(0, 1)
        need = (2 * projection - 1).clamp(0, 1.5)
        lift, atten, restore = self.net(x).unbind(-1)
        lift = (need + 0.36).clamp_max(1.7) * likely * (0.15 + 0.85 * agreement) * lift.sigmoid()
        cut = 0.73 * (atten - 2.9).sigmoid() * valid
        severe = (10.0 ** (-2 * delta).clamp(-8, 2) * corr - 2.3).clip(0, 7)
        boost = strong * agreement * (restore - 2.0).sigmoid()
        gain = 1.0 + valid * (smooth(lift - cut) + severe * smooth(boost))
        # Never amplify an already louder spectrum. Cap the rise at 12 dB.
        ratio = 10.0 ** (2 * delta).clamp(-8, 2)
        return gain.minimum((1.15 / ratio).clamp(1, 4))

    @torch.no_grad()
    def export(self, path):
        flat = [(p.T if p.ndim == 2 else p).contiguous().view(-1) for p in self.parameters()]
        values = torch.cat(flat).numpy().astype("<f4")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite recovery checkpoint")
        values.tofile(path)

    @torch.no_grad()
    def load_packed(self, path):
        v = np.fromfile(path, dtype="<f4")
        if len(v) != sum(p.numel() for p in self.parameters()) or not np.isfinite(v).all():
            raise ValueError("Invalid recovery checkpoint")
        for p in self.parameters():
            block, v = v[: p.numel()], v[p.numel() :]
            p.copy_(torch.from_numpy(block.reshape(p.T.shape).T if p.ndim == 2 else block))


def products(moments, gain):
    """Recover powers and projections of the exact overlap-add waveform."""
    weights = torch.stack((gain[:, 5 : 5 + FRAMES], gain[:, 4 : 4 + FRAMES]), dim=-1)
    gram = moments[..., :16].reshape(-1, FRAMES, 4, 4)
    events = moments[..., 16:].reshape(-1, FRAMES, 2, 4)

    def products_with(matrix):
        along = (matrix[..., :2, 2:] * weights.unsqueeze(-2)).sum(-1)
        return torch.stack(
            (matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 0, 1], along[..., 0], along[..., 1]),
            dim=-1,
        )

    power = (weights * (gram[..., 2:, 2:] * weights.unsqueeze(-2)).sum(-1)).sum(-1).clamp_min(0.0)
    return torch.cat((products_with(gram), power.unsqueeze(-1)), dim=-1), products_with(events)


def partial(s, e, se, ys, ye):
    """Component along one source after projecting out the other."""
    ratio = se / e.clamp_min(1e-16)
    return (ys - ye * ratio) / (s - se * ratio).clamp_min(1e-16)


def mean(x, w, dim=None):
    return (x * w).sum(dim) / w.sum(dim).clamp_min(1.0)


def objective(model, x, m, args):
    gain = model(x)
    restored, events = products(m, gain)
    base, _ = products(m, torch.ones_like(gain))

    # Work in 40 ms windows, after 160 ms of filter settling. The
    # annotation term below still covers replies in the very first block.
    def windows(y):
        return y[:, 16:].reshape(len(y), -1, 4, 6).mean(2).unbind(-1)

    s, e, se, ys, ye, y = windows(restored)
    _, _, _, bs, be, b = windows(base)
    peak = s.amax(1, keepdim=True).clamp_min(1e-8)
    room = e.amax(1, keepdim=True).clamp_min(1e-8)
    speech = s > 0.00035 * peak
    remote = e > 0.0002 * room
    control = x[:, 5 : 5 + FRAMES, 0] >= 0
    valid = control[:, 16:].reshape(len(m), -1, 4).any(-1)
    active = speech & valid
    overlap = active & remote
    far = (s < peak * 1e-5) & remote & valid
    norm = s + 0.0001 * peak
    err = (y + s - 2 * ys).clamp_min(0.0)
    g = partial(s, e, se, ys, ye)
    echo = partial(e, s, se, ye, ys)
    raw_echo = partial(e, s, se, be, bs)
    miss = (0.985 - g).clip(0, 1)
    over = (g - 1.0).clip(0, 2)

    # Each call carries equal weight, including brief acknowledgements.
    usable = active.any(1)
    event = events.sum(1)
    eg = partial(*event.unbind(-1))
    event_loss = mean((1.0 - eg).clamp(-1.5, 1.0).square(), event[:, 0] > 1.0e-10)
    frame = torch.log1p(err / norm)
    segment = ((s + 1.0e-10).sqrt() - (y + 1.0e-10).sqrt()).abs() / norm.sqrt()
    error = (
        0.46 * frame
        + args.miss * miss.square()
        + args.excess * over.square()
        + 0.12 * torch.log1p(segment)
    )
    near = mean(mean(error, active, 1), usable)
    sdr = mean(torch.log1p((err * active).sum(1) / ((norm * active).sum(1) + 1.0e-10)), usable)

    # Penalize extra speaker leakage relative to the unchanged denoiser.
    floor = 1.0e-10 + 1.0e-6 * e
    relative = (y + floor).log() - (b + floor).log()
    totals = (((y + floor) * far).sum(1) + 1.0e-10).log() - (
        ((b + floor) * far).sum(1) + 1.0e-10
    ).log()
    penalty = mean(0.25 * totals + F.relu(totals - 0.14).square(), far.sum(1) >= 4)
    detail = mean(F.relu(relative - 0.52).clip(0, 6).square(), far)
    leakage = (e * echo.square() + 0.003 * s + floor).log() - (
        e * raw_echo.square() + 0.003 * s + floor
    ).log()
    overlap_loss = mean(F.relu(leakage - 0.36).clip(0, 6).square(), overlap)
    lg = gain.clamp_min(0.1).log()
    loss = (
        near
        + 0.16 * sdr
        + args.event * event_loss
        + args.far * (penalty + 0.29 * detail)
        + args.leak * overlap_loss
        + args.reg * lg.square().mean()
        + args.smooth * lg.diff(dim=-1).square().mean()
    )
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite gain loss")
    return loss


def read(root, counts, splits):
    paths = [root / f"{split}-{i:05}.npz" for split in splits for i in range(counts[split])]
    f = np.empty((len(paths), TOTAL, 19), np.float32)
    m = np.empty((len(paths), FRAMES, 24), np.float32)
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            f[i], m[i] = data["features"], data["moments"]
    return torch.from_numpy(f), torch.from_numpy(m)


def batch(f, m, indices):
    # Every utterance contributes to every available lookahead budget.
    selected = f[indices]
    x = torch.stack([inputs(selected, i) for i in range(CONTEXT + 1)], 1)
    targets = m[indices, None].expand(-1, CONTEXT + 1, -1, -1)
    return x.flatten(0, 1), targets.flatten(0, 1)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cache = json.loads((args.root / "levels.json").read_text())
    if cache["format"] != 1 or cache["rate"] != RATE:
        raise ValueError("Incompatible level cache")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps({**vars(args), "cache": cache}, default=str, indent=2) + "\n"
    )
    dev = read(args.root, cache["counts"], DEV)
    f, m = read(args.root, cache["counts"], TRAIN)
    print(f"{len(f)} training cases, {len(dev[0])} development cases", flush=True)
    model = Level()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.002)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = []
        for idx in torch.randperm(len(f)).split(args.batch):
            loss = objective(model, *batch(f, m, idx), args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            train_loss.append(loss.item())
        model.eval()
        with torch.no_grad():
            validation = [
                objective(model, *batch(*dev, idx), args).item()
                for idx in torch.arange(len(dev[0])).split(24)
            ]
        score = np.mean(validation)
        print(f"epoch {epoch} train {np.mean(train_loss):.7f} dev {score:.7f}", flush=True)
        model.export(args.output / f"epoch-{epoch:02}.f32")
        if score < best:
            best = score
            model.export(args.output / "best.f32")
        if epoch in (args.epochs // 2, int(args.epochs * 0.85)):
            for param in opt.param_groups:
                param["lr"] *= 0.45
    print("Best SHA-256", hashlib.sha256((args.output / "best.f32").read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--epochs", type=int, default=11)
    cli.add_argument("--seed", type=int, default=75918)
    weights = {
        "lr": 0.004,
        "miss": 1.5,
        "excess": 0.75,
        "event": 0.61,
        "far": 0.10,
        "leak": 0.05,
        "reg": 0.012,
        "smooth": 0.15,
    }
    for key, default in weights.items():
        cli.add_argument(f"--{key}", type=float, default=default)
    args = cli.parse_args()
    if min(args.epochs, args.batch) < 1 or args.lr <= 0:
        cli.error("Use positive epochs, batch size and learning rate")
    train(args)
