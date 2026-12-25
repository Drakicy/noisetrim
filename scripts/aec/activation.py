"""Offline 48 kHz voice activation checks for the matched speakerphone replays."""

import numpy as np
from calls import RATE

# Common VoIP packet duration. These gates run on the *output* in the simulator.
# They do not add latency, thresholds or dependencies to the live audio path.
FRAME = RATE // 50
LEVELS = (-54, -45, -36)
HANGOVER = 10


def level_gate(power, db, hold=HANGOVER):
    """Keep passing frames for hold additional 20 ms frames after the last trigger."""
    if hold < 0 or int(hold) != hold:
        raise ValueError("Invalid gate hold")
    index = np.arange(len(power))
    above = power >= 10.0 ** (db / 10)
    latest = np.maximum.accumulate(np.where(above, index, -hold - 1))
    return index - latest <= hold


def detectors(samples, *, webrtc=False):
    """Reset all detector state for each independent playback, including silence."""
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected finite mono samples")
    padded = np.pad(samples.astype(float, copy=False), (0, -len(samples) % FRAME))
    frames = padded.reshape(-1, FRAME)
    energy = np.mean(np.square(frames), axis=1)
    masks = {f"rms{db}": level_gate(energy, db) for db in LEVELS}
    if webrtc:
        import webrtcvad

        vad = webrtcvad.Vad(2)
        pcm = np.clip(np.rint(frames * 32768), -32768, 32767).astype(np.int16)
        masks["webrtc2"] = np.array([vad.is_speech(x.tobytes(), RATE) for x in pcm])
    return {name: np.repeat(mask, FRAME)[: len(samples)] for name, mask in masks.items()}


def gain_db(voice, signal):
    """Signed projection, with negative or tiny gains treated as a lost reply."""
    return float(20 * np.log10(np.clip((voice @ signal) / (voice @ voice), 1e-5, 1e5)))


def score(voice, plus, minus, clean_mask, plus_mask, minus_mask, far_mask):
    signals = (voice, plus, minus)
    masks = (clean_mask, plus_mask, minus_mask, far_mask)
    if any(v.ndim != 1 or not np.isfinite(v).all() for v in signals):
        raise ValueError("Expected finite aligned audio")
    if any(m.dtype != bool for m in masks) or any(
        x.shape != voice.shape for x in (*signals, *masks)
    ):
        raise ValueError("Expected sample-aligned gate decisions")
    if voice @ voice <= 1e-10:
        raise ValueError("Empty reply")
    # Count covered clean voice energy, not the energy of the remaining echo.
    weight = 100.0 * np.square(voice) / (voice @ voice)
    transmit = 0.5 * (plus_mask.astype(float) + minus_mask)
    # Opposite polarity cancels a fixed residual echo. A nonlinear processor or
    # a sign-dependent gate can change the echo too, so interpret this metric
    # together with the matched far-only control and the ungated projection.
    gated = 0.5 * (plus * plus_mask - minus * minus_mask)
    return {
        "clean_pass_pct": float(weight @ clean_mask),
        "pass_pct": float(weight @ transmit),
        "open_without_reply_pct": 100.0 * float(np.mean(far_mask)),
        "ungated_gain_db": gain_db(voice, 0.5 * (plus - minus)),
        "gated_gain_db": gain_db(voice, gated),
    }


def evaluate(voice, recordings, regions, *, webrtc=False):
    """Apply gates to full streams before taking the reply or its first syllable."""
    if len(recordings) != 3 or any(s.shape != (len(voice), 3) for s in recordings):
        raise ValueError("Expected both signs and the no-reply control")
    clean = detectors(voice, webrtc=webrtc)
    for channel, stage in [(1, "aec"), (2, "out")]:
        plus, minus, absent = (s[:, channel] for s in recordings)
        gates = [detectors(audio, webrtc=webrtc) for audio in (plus, minus, absent)]
        for name, control in clean.items():
            for portion in ("reply", "onset"):
                sl = regions[portion]
                result = score(
                    voice[sl], plus[sl], minus[sl], control[sl], *(v[name][sl] for v in gates)
                )
                yield {"stage": stage, "detector": name, "portion": portion, **result}
