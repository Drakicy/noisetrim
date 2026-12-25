"""Generate paired 48 kHz calls. No audio devices or network requests."""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy import signal

RATE = 48_000
HOP = 480
LENGTH = 8 * RATE


def order(value):
    return hashlib.sha256(str(value).encode()).digest()


def read(path, start=0, frames=-1):
    samples, rate = sf.read(path, start=start, frames=frames, dtype="float32")
    if rate != RATE or not np.isfinite(samples).all():
        raise ValueError(f"Expected finite 48 kHz audio in {path}")
    return samples


def level(x, db):
    """Set the 90th percentile 20 ms RMS, independent of the pause fraction."""
    blocks = x[: len(x) // 960 * 960].reshape(-1, 960)
    rms = np.sqrt(np.mean(blocks**2, axis=-1))
    ref = max(np.quantile(rms, 0.9), 0.1 * rms.max(), 1e-8)
    return x * np.float32(min(10 ** (db / 20) / ref, 0.96 / max(np.max(abs(x)), 1e-8)))


def opus(x, kbps):
    # The reference is what actually played, including decoder artifacts.
    fmt = ["-f", "f32le", "-ar", str(RATE)]
    ff = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1"]
    enc = (
        ff
        + fmt
        + [
            "-ac",
            "1",
            "-i",
            "-",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-frame_duration",
            "20",
            "-b:a",
            f"{kbps}k",
            "-f",
            "opus",
            "-",
        ]
    )
    dec = ff + ["-i", "-"] + fmt + ["-ac", "2", "-"]
    packet = subprocess.check_output(enc, input=x.astype("<f4").tobytes())
    stereo = np.frombuffer(subprocess.check_output(dec, input=packet), "<f4").reshape(-1, 2)
    if len(stereo) != len(x):
        raise ValueError("Opus round trip changed duration")
    return stereo.mean(axis=1)


def room(x, rng, delay, distortion):
    """One direct path, early reflections and an exponentially decaying tail."""
    rt60 = rng.uniform(0.12, 0.62)
    n = int(0.32 * RATE)
    t = np.arange(n) / RATE
    ir = rng.normal(0, 1, n) * np.exp(-6.91 * t / rt60)
    ir[: int(0.012 * RATE)] = 0
    ir *= rng.uniform(0.08, 0.55) / np.linalg.norm(ir)
    ir[0] = 1
    ir[rng.integers(45, 5 * HOP, size=12)] += rng.uniform(-0.31, 0.31, 12)
    if distortion:
        x = np.tanh(rng.uniform(2, 12) * x)
    band = signal.butter(
        2, [rng.uniform(80, 320), rng.uniform(5500, 18500)], btype="bandpass", fs=RATE, output="sos"
    )
    y = signal.fftconvolve(signal.sosfilt(band, x), ir)
    return np.pad(y[: len(x) - delay], (delay, 0)).astype("f")


@lru_cache(maxsize=4)
def speakers(folder, split):
    # Keep speech used by the repository's regression tests out of training.
    files = {}
    for path in sorted(folder.glob("*_mic2.flac")):
        speaker, number, _ = path.name.split("_")
        if speaker in {"p226", "p232", "p236", "p257"} or int(number) < 25:
            continue
        files.setdefault(speaker, []).append(path)
    names = sorted(files, key=order)
    keys = {"train": names[8:], "dev": names[:4], "test": names[4:8]}[split]
    if len(keys) < 2:
        raise ValueError(f"Missing VCTK speakers in {folder}")
    return [files[key] for key in keys]


def voice(files, n, rng):
    audio = []
    total = 0
    while total < n:
        x = read(files[rng.integers(len(files))])
        active = np.flatnonzero(abs(x) > 0.015 * np.max(abs(x)))
        if not len(active):
            continue
        x = x[max(0, active[0] - 960) : active[-1] + rng.integers(2400, 12000)]
        audio.append(x)
        total += len(x)
    return np.concatenate(audio)[:n]


def dialogue_ids(root, split):
    data = root / "chat" / "annotations.jsonl"
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line]
    names = []
    for english in (True, False):
        group = sorted(
            (
                row["dialogue_id"]
                for row in rows
                if row["scenario"] == "multi_qa"
                and ("-en-" in row["dialogue_id"]) == english
                and {"backchannel", "interruption"} & {t["kind"] for t in row["turns"]}
            ),
            key=order,
        )
        if len(group) < (140 if split == "group" else 120):
            raise ValueError(f"Incomplete dialogue index in {data}")
        names.extend({"train": group[:100], "dev": group[100:120], "group": group[120:140]}[split])
    return names


@lru_cache(maxsize=4)
def conversations(root, split):
    events = []
    for name in dialogue_ids(root, split):
        path = root / "chat" / name
        turns = json.loads(path.with_suffix(".timeline.json").read_text(encoding="utf-8"))
        for turn in turns:
            if turn["kind"] in {"backchannel", "interruption"} and any(
                s["speaker"] == "assistant" and s["start_sec"] <= turn["start_sec"] < s["end_sec"]
                for s in turns
            ):
                events.append((path.with_suffix(".flac"), turn))
    return events


def device_id(path):
    return path.name.rsplit("_", 2)[0]


@lru_cache(maxsize=4)
def recordings(root, split):
    base = root / "datasets" / "test_set_icassp2022"
    pairs = sorted(
        base.glob("*/*_mic.wav"), key=lambda p: order(p.relative_to(root).as_posix()[:-7])
    )
    if split == "dev":
        names = [
            "doubletalk",
            "doubletalk-with-movement",
            "farend-singletalk",
            "farend-singletalk-with-movement",
            "nearend-singletalk",
        ]
        return [
            p
            for name in names
            for p in [p for p in pairs if p.name.endswith(f"_{name}_mic.wav")][
                : 16 if name.startswith("near") else 32
            ]
        ]
    excluded = {device_id(p) for p in recordings(root, "dev")}
    return [p for p in pairs if "farend-singletalk" in p.name and device_id(p) not in excluded]


@dataclass
class Call:
    mic: np.ndarray
    playback: np.ndarray
    target: np.ndarray
    kind: str
    batch: int
    event: tuple | None = None


def simulate(local, far, rng, kind, ser, effect, batch=1, event=None, codec=True):
    n = len(far)
    far = level(far, rng.uniform(-27, -13))
    if codec:
        far = opus(far, rng.choice([32, 48, 64]))
    delay = int(
        rng.choice(
            [rng.integers(40, 280), rng.integers(280, 5400), rng.integers(5400, 14000)],
            p=[0.3, 0.6, 0.1],
        )
    )
    echo = room(far, rng, delay, effect in {"clip", "move", "gain"})
    at = int(rng.uniform(0.39, 0.66) * n)
    if effect == "move":
        new = room(far, rng, delay + rng.integers(-32, 900), True)
        echo += np.clip((np.arange(n) - at) / HOP, 0, 1) * (new - echo)
    if effect == "gain":
        echo[at:] *= rng.choice([0.28, 2.8])
    if effect == "drift":
        t = np.arange(n)
        echo = np.interp(t * (1 + rng.uniform(-160, 160) * 1e-6), t, echo).astype("f")
    if effect == "headphones":
        echo[at:] = 0
    db = rng.uniform(-33, -19)
    echo = level(echo, db)
    local = level(local, max(-54.0, min(-15.0, db + ser)))
    noise = signal.lfilter([1], [1, -0.86], rng.standard_normal(n)).astype("f")
    noise = level(noise, rng.uniform(-78, -52))
    mic = np.clip(local + echo + noise, -1, 1)
    return Call(mic, far, local, kind, batch, event)


def generate(root, split, i):
    """Independently seeded examples. Test uses separate BoxlyX conversations."""
    if split == "field":
        return field(root, i)
    if split == "reply":
        return recorded_reply(root, i)
    rng = np.random.default_rng([4817, ["train", "dev", "test"].index(split), i])
    n = LENGTH
    effect = rng.choice(
        ["room", "clip", "move", "gain", "drift", "headphones"],
        p=[0.32, 0.20, 0.14, 0.13, 0.15, 0.06],
    )
    ser = rng.uniform(-19, 9)
    batch = int(rng.choice([1, 2, 3, 5]))
    if split == "test":
        files = sorted((root / "natural").glob("*.wav"))
        if len(files) != 4:
            raise ValueError("Expected the four BoxlyX stereo recordings")
        idx = i % len(files)
        start = i // len(files) * n
        tracks = read(files[idx], start, n)
        if tracks.shape != (n, 2):
            raise IndexError("No complete call left")
        local, far = tracks.T
        if (i // len(files) + idx) % 2:
            local, far = far, local
        return simulate(local, far, rng, "natural", ser, effect, batch)
    codec = split == "dev" or rng.random() < 0.4
    if i % 4 == 0:
        events = conversations(root, split)
        path, turn = events[(i // 4) % len(events)]
        onset = round(turn["start_sec"] * RATE)
        start = max(0, min(onset - rng.integers(2 * RATE, 5 * RATE), sf.info(path).frames - n))
        local, far = read(path, start, n).T
        event = onset - start, min(n, round(turn["end_sec"] * RATE) - start)
        return simulate(local, far, rng, turn["kind"], ser, effect, batch, event, codec)
    pool = speakers(root / "vctk", split)
    a, b = rng.choice(len(pool), size=2, replace=False)
    local = voice(pool[a], n, rng)
    lead = rng.integers(0, 5 * RATE)
    if i % 4 == 1 and split == "train":
        pairs = recordings(root, "train")
        if not pairs:
            raise ValueError("Missing ICASSP 2022 training pairs")
        path = pairs[(i // 4) % len(pairs)]
        speaker = path.with_name(path.name.replace("_mic.", "_lpb."))
        length = min(sf.info(path).frames, sf.info(speaker).frames)
        start = rng.integers(max(1, length - n))
        echo, far = (read(p, start, n) for p in [path, speaker])
        db = rng.uniform(-32, -19)
        local[:lead] = 0
        local = level(local, max(-52.0, db + ser))
        return Call(np.clip(level(echo, db) + local, -1, 1), far, local, "device", batch)
    far = voice(pool[b], n, rng)
    if split == "dev":
        lead = 3 * RATE
        ser = [-18, -12, -6, 0][(i // 4) % 4]
        effect = ["room", "clip", "gain", "move", "drift", "headphones"][(i + i // 8) % 6]
    elif rng.random() < 0.12:
        lead = n
    local[:lead] = 0
    local[lead : lead + HOP] *= np.linspace(0, 1, min(n - lead, HOP))
    return simulate(local, far, rng, effect, ser, effect, batch, codec=codec)


@lru_cache(maxsize=4)
def device_sources(root, *, final=False):
    """Keep 2023 microphones and the second dialogue set out of development."""
    if final:
        folder = root / "datasets" / "blind_test_set_icassp2023" / "farend-singletalk"
        paths = sorted(folder.glob("*_mic.wav"), key=lambda p: order(p.name))
    else:
        paths = [p for p in recordings(root, "dev") if "farend-singletalk" in p.name]
    events = sorted(
        conversations(root, "group" if final else "dev"),
        key=lambda x: order((x[0].name, x[1]["start_sec"])),
    )
    if not events or not paths:
        raise ValueError("Missing chat turns or far-end microphone recordings")
    return tuple((path, *events[i % len(events)]) for i, path in enumerate(paths))


def device_chat(root, i, *, final=False):
    """Mix a known reply with an actual recorded loudspeaker echo and noise."""
    path, source, turn = device_sources(root, final=final)[i // 2]
    onset = round(turn["start_sec"] * RATE)
    length = min(4 * RATE, round(turn["end_sec"] * RATE) - onset)
    reply = read(source, onset, length)[:, 0].copy()
    reply[:240] *= np.linspace(0, 1, 240)
    reply[-240:] *= np.linspace(1, 0, 240)

    # Choose the loudest eligible half-second from the raw mic so that the
    # reply really does interrupt playback, with three seconds to converge.
    ref = path.with_name(path.name.replace("_mic.", "_lpb."))
    n = min(sf.info(path).frames, sf.info(ref).frames)
    echo = read(path, 0, n)
    lead = 3 * RATE
    step = RATE // 2
    choices = range(0, n - LENGTH + 1, step)
    start = max(choices, key=lambda a: np.sum(echo[a + lead : a + lead + step] ** 2))
    playback = read(ref, start, LENGTH)
    echo = echo[start : start + LENGTH]
    event = (lead, lead + length)
    target = np.zeros_like(echo)
    target[slice(*event)] = reply
    # Scale both microphone components together if headroom is limited.
    ser = (-12, -3)[i % 2]
    ratio = np.linalg.norm(echo[slice(*event)]) / max(np.linalg.norm(reply), 1e-8)
    target *= ratio * 10 ** (ser / 20)
    mic = target + echo
    scale = 0.95 / max(0.95, np.max(abs(mic)))
    # Reuse the same timing at both reply levels. The original recordings
    # carry audio, not loopback callback times. The schedule is simulated.
    batch = (1, 1, 1, 3, 5, 6)[i // 2 % 6] if final else 1
    return Call(mic * scale, playback, target * scale, f"device_{ser}dB", batch, event)


@lru_cache(maxsize=2)
def local_recordings(root):
    excluded = {device_id(p) for p in recordings(root, "dev")}
    folder = root / "datasets" / "test_set_icassp2022"
    return sorted(
        (p for p in folder.glob("*/*_nearend-singletalk_mic.wav") if device_id(p) not in excluded),
        key=lambda p: order(p.name),
    )


def field(root, i):
    """Preserve native device levels and mix short replies over real echo.

    Each group has three playback-only cases, two VCTK replies and three
    recorded local voices. One uses a simulated playback path. No new
    development or evaluation device IDs enter this training set.
    """
    rng = np.random.default_rng([6347, i])
    index, kind = divmod(i, 8)
    local = np.zeros(LENGTH, dtype="f")
    db = rng.uniform(-15, 8)
    if kind >= 3:
        if kind in (4, 6, 7):
            voices = local_recordings(root)
            path = voices[(index + {4: 0, 6: 53, 7: 104}[kind]) % len(voices)]
            start = rng.integers(sf.info(path).frames - LENGTH + 1)
            local = read(path, start, LENGTH)
        else:
            pool = speakers(root / "vctk", "train")
            local = voice(pool[rng.integers(len(pool))], LENGTH, rng)
            if rng.random() < 0.7:
                local = room(local, rng, 0, False)
        begin = rng.integers(0, 4 * RATE) if kind != 6 else 0
        duration = int(rng.uniform(0.6, 6.0) * RATE) if kind != 4 else LENGTH
        end = min(begin + duration, LENGTH)
        local[:begin] = 0
        local[end:] = 0
        local[begin : begin + HOP] *= np.linspace(0, 1, HOP)
        local[end - HOP : end] *= np.linspace(1, 0, HOP)
        if kind == 7:
            pool = speakers(root / "vctk", "train")
            far = voice(pool[rng.integers(len(pool))], LENGTH, rng)
            return simulate(
                local, far, rng, "field", db, rng.choice(["drift", "clip", "room", "move"]), 1
            )
    pairs = recordings(root, "train")
    path = pairs[(index * 7 + kind) % len(pairs)]
    ref = path.with_name(path.name.replace("_mic.", "_lpb."))
    start = rng.integers(min(sf.info(path).frames, sf.info(ref).frames) - LENGTH + 1)
    echo = read(path, start, LENGTH)
    playback = read(ref, start, LENGTH)
    # Keep natural device levels on two out of three pure echo recordings.
    if kind in (2, 5):
        echo = level(echo, rng.uniform(-42, -12))
    if kind >= 3:
        mixed = float(np.sqrt(np.mean(echo**2)))
        scale = 20 * np.log10(max(1e-8, mixed)) + db + 4
        local = level(local, np.clip(scale, -52, -12))
    return Call(np.clip(echo + local, -1, 1), playback, local, "field", 1)


def recorded_reply(root, i):
    """Interrupt a training device's unmodified playback with a local chat turn."""
    rng = np.random.default_rng([21937, i])
    pairs = recordings(root, "train")
    events = conversations(root, "train")
    path = pairs[(23 * i + 19) % len(pairs)]
    source, turn = events[i % len(events)]
    ref = path.with_name(path.name.replace("_mic.", "_lpb."))
    n = min(sf.info(path).frames, sf.info(ref).frames)
    start = rng.integers(n - LENGTH + 1)
    echo = read(path, start, LENGTH)
    playback = read(ref, start, LENGTH)
    offset = round(turn["start_sec"] * RATE)
    length = min(5 * RATE, round(turn["end_sec"] * RATE) - offset)
    reply = read(source, offset, length)[:, 0].copy()
    edge = min(HOP // 2, len(reply) // 2)
    if edge:
        reply[:edge] *= np.linspace(0, 1, edge)
        reply[-edge:] *= np.linspace(1, 0, edge)
    # Include responses immediately after connection and after convergence.
    onset = rng.integers(min(5 * RATE, LENGTH - len(reply)) + 1)
    end = onset + len(reply)
    ser = rng.uniform(-16.0, 5.0)
    loudness = np.sqrt(np.mean(echo[onset:end] ** 2))
    db = np.clip(20 * np.log10(max(1.0e-7, loudness)) + ser, -54.0, -16.0)
    target = np.zeros_like(echo)
    target[onset:end] = level(reply, db)
    mic = target + echo
    scale = 0.96 / max(0.96, np.max(abs(mic)))
    return Call(mic * scale, playback, target * scale, turn["kind"], 1, (onset, end))
