"""Long overlapping replies for full-reference audio quality checks at 48 kHz."""

from functools import lru_cache
from itertools import permutations

import numpy as np
from calls import HOP, RATE, Call, level, room, speakers, voice
from group import receive
from scipy import signal

COUNT = 96
LEAD = 5 * RATE // 2
LENGTH = LEAD + 8 * RATE
EVENT = (LEAD + RATE // 2, LENGTH - RATE // 2)


def long_call(root, index, split):
    """Eight schedules per ordered local/remote speaker pair, no test/train sharing."""
    pool = speakers(root / "vctk", split)
    if len(pool) != 4 or split not in ("dev", "test") or not 0 <= index < COUNT:
        raise ValueError("Expected four VCTK talkers per evaluation split and an index in 0..95")
    pairs = list(permutations(range(4), 2))
    variation, pair = divmod(index, len(pairs))
    near, far = pairs[pair]
    rng = np.random.default_rng([4881, index, int(split == "test")])
    other = rng.choice([i for i in range(4) if i not in (near, far)])
    start, end = EVENT
    target = np.zeros(LENGTH, "f")
    local = voice(pool[near], end - start, rng).copy()
    edge = np.linspace(0, 1, HOP)
    local[:HOP] *= edge
    local[-HOP:] *= edge[::-1]
    target[start:end] = local

    def remote(talker):
        speech = level(voice(pool[talker], LENGTH, rng), rng.uniform(-25, -19))
        loss = rng.random(LENGTH // (2 * HOP)) < rng.uniform(0.01, 0.06)
        return receive(speech, rng.choice([32, 48, 64]), loss)

    main = remote(far)
    extra = remote(other)
    # A second caller speaks over the reply. Independent panning, codec
    # state, losses and acoustic paths prevent a trivially mono reference.
    envelope = np.minimum(np.arange(LENGTH) - 4 * RATE, 8 * RATE - np.arange(LENGTH))
    extra *= (envelope / HOP).clip(0, 1)
    playback = np.column_stack((main + 0.4 * extra, extra + 0.4 * main))
    playback *= 0.97 / max(0.97, np.max(abs(playback)))
    delay = rng.choice([66, 576, 1536, 3360])
    left = room(playback[:, 0], rng, delay, variation >= 4)
    right = room(playback[:, 1], rng, delay + rng.integers(-45, 80), variation >= 4)
    echo = level(left + right, -23.0)
    # Cycle through the levels and packet sizes independently for each pair.
    ser = [-15, -10, -5, 0][variation % 4]
    batch = [1, 3, 5, 6][(pair + variation // 4 + variation) % 4]
    target *= np.linalg.norm(echo[start:end]) / max(np.linalg.norm(local), 1e-8) * 10 ** (ser / 20)
    mic = target + echo + level(rng.standard_normal(LENGTH).astype("f"), -61)
    scale = 0.95 / max(0.95, np.max(abs(mic)))
    return Call(mic * scale, playback, target * scale, f"sustained_{ser}dB", batch, EVENT)


@lru_cache(maxsize=1)
def estimator():
    import jax
    import visqol_jax

    @jax.jit
    def score(reference, actual):
        # Both stages are already placed at their measured sample positions.
        # Do not let the scorer search for a better lag for either system.
        result = visqol_jax.visqol_audio(
            reference,
            actual,
            sample_rate=RATE,
            disable_global_alignment=True,
            disable_realignment=True,
            search_window_radius=0,
        )
        return result.moslqo, result.vnsim

    return score


def quality(call, stages):
    """ViSQOL audio mode, 32 ERB bands up to Nyquist, on the full eight seconds."""
    if len(call.target) != LENGTH or stages.shape != (LENGTH, 3):
        raise ValueError("Wrong length for the full-band listening test")
    near = signal.sosfilt(signal.butter(2, 80, "high", fs=RATE, output="sos"), call.target)
    voice = near[LEAD:].astype("f")
    metrics = {}
    for label, audio in zip(("mic", "aec", "out"), stages[LEAD:].T, strict=True):
        mos, similarity = estimator()(voice, audio.astype("f"))
        if not np.isfinite([mos, similarity]).all():
            raise ValueError(f"No valid ViSQOL score for {label}")
        metrics[label + "_visqol"] = float(mos)
        metrics[label + "_vnsim"] = float(similarity)
    return metrics


def calibrate(root):
    """Show the metric's response to known changes, including a silent output."""
    call = long_call(root, 0, "dev")
    reference = call.target[LEAD:]
    variants = {
        "identical": reference,
        "half level": reference * 0.5,
        "shift 50 ms": np.roll(reference, RATE // 20),
        "Opus 48 kb/s": receive(reference, 48, np.zeros(len(reference) // (2 * HOP))),
        "7.2 kHz low-pass": signal.sosfilt(
            signal.butter(4, 7200, fs=RATE, output="sos"), reference
        ),
        "3.5 kHz low-pass": signal.sosfilt(
            signal.butter(4, 3500, fs=RATE, output="sos"), reference
        ),
        "microphone": call.mic[LEAD:],
        "unrelated noise": np.random.default_rng(42).standard_normal(len(reference)) * 0.02,
        "silence": np.zeros_like(reference),
    }
    print("change,MOS-LQO,VNSIM")
    for label, x in variants.items():
        mos, sim = estimator()(reference, x.astype("f"))
        print(f"{label},{float(mos):.6f},{float(sim):.6f}", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=calibrate.__doc__)
    parser.add_argument("data", type=Path)
    calibrate(parser.parse_args().data)
