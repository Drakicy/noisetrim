"""Known quiet replies over speaker paths measured in 14 rooms at 48 kHz."""

from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from calls import HOP, LENGTH, RATE, Call, conversations, level, opus, order, read
from scipy import signal


@lru_cache(maxsize=2)
def responses(root):
    with ZipFile(root / "rochester" / "rooms.zip") as archive:
        files = sorted(
            name for name in archive.namelist() if name.endswith(".wav") and "/." not in name
        )
    if len(files) != 90 or len({p.split("/")[0] for p in files}) != 14:
        raise ValueError("Unexpected Rochester response set")
    return files


def impulse(root, name):
    with ZipFile(root / "rochester" / "rooms.zip") as archive:
        ir = read(BytesIO(archive.read(name)))
    # These sweeps have a nominal one-second timing offset. Preserve the
    # five milliseconds before the anchor, and the complete measured tail.
    if ir.ndim != 1 or abs(int(np.argmax(abs(ir))) - RATE) > HOP:
        raise ValueError(f"Unexpected time origin in {name}")
    return ir[RATE - HOP // 2 :]


@lru_cache(maxsize=2)
def events(root):
    # Reuse only held-out dialogue sources. Keep both levels of a reply
    # paired with exactly the same playback, room, and packet schedule.
    items = conversations(root, "group")
    return sorted(items, key=lambda x: order((x[0].name, x[1]["start_sec"])))


def measured_call(root, case, *, brief=False):
    i, strength = divmod(case, 2)
    ir = impulse(root, responses(root)[i])
    path, turn = events(root)[i]
    onset = round(turn["start_sec"] * RATE)
    duration = min(4 * RATE, round(turn["end_sec"] * RATE) - onset)
    start = max(0, min(onset - 3 * RATE, sf.info(path).frames - LENGTH))
    far = read(path, start, LENGTH)[:, 1]
    playback = opus(level(far, -20), (32, 48, 64)[i % 3])
    # Simulate different output device latencies independently of the
    # acoustic response, including a fast speaker and late monitor packets.
    lag = (0, 384, 1680, 4800)[i % 4]
    echo = signal.fftconvolve(playback, ir)[: LENGTH - lag]
    echo = level(np.pad(echo, (lag, 0)), -25)
    if brief:
        from brief import clips, samples

        reply = samples(root, clips()[i])
        duration = len(reply)
    else:
        reply = read(path, onset, duration)[:, 0].copy()
    if duration < HOP or len(reply) != duration:
        raise ValueError(f"Bad reply length in {path}")
    reply[:240] *= np.linspace(0, 1, 240)
    reply[-240:] *= np.linspace(1, 0, 240)
    # Anchor the interruption at an active remote utterance after a
    # three-second convergence period. The remote speaker can still pause.
    count = min(duration, RATE // 2)
    lead = max(
        range(3 * RATE, LENGTH - duration + 1, HOP),
        key=lambda j: float(np.sum(echo[j : j + count] ** 2)),
    )
    event = lead, lead + duration
    voice = np.linalg.norm(reply)
    remote = np.linalg.norm(echo[slice(*event)])
    if min(voice, remote) < 1e-6:
        raise ValueError(f"Missing speech in case {i}")
    ser = (-12, -3)[strength]
    target = np.zeros_like(echo)
    target[slice(*event)] = reply * (remote / voice) * 10 ** (ser / 20)
    mic = echo + target
    scale = 0.95 / max(0.95, np.max(abs(mic)))
    batch = (1, 2, 3, 5, 6)[i % 5]
    suite = "brief" if brief else "measured"
    return Call(mic * scale, playback, target * scale, f"{suite}_{ser}dB", batch, event)
