"""48 kHz group calls with two remote talkers and Opus packet loss."""

import ctypes as ct
import ctypes.util
from functools import lru_cache

import numpy as np
import soundfile as sf
from calls import HOP, LENGTH, RATE, Call, conversations, level, read, room


@lru_cache(maxsize=1)
def opus():
    """Only libopus is needed. Use its actual lost-packet decoder."""
    lib = ct.util.find_library("opus")
    if not lib:
        raise RuntimeError("The group suite needs a shared libopus library")
    api = ct.CDLL(lib)
    ptr, integer = ct.c_void_p, ct.c_int
    for name, result, args in (
        ("encoder_create", ptr, [integer, integer, integer, ct.POINTER(integer)]),
        ("decoder_create", ptr, [integer, integer, ct.POINTER(integer)]),
        ("encoder_ctl", integer, [ptr, integer]),
        ("encode_float", integer, [ptr, ptr, integer, ptr, integer]),
        ("decode_float", integer, [ptr, ptr, integer, ptr, integer, integer]),
        ("encoder_destroy", None, [ptr]),
        ("decoder_destroy", None, [ptr]),
    ):
        fn = getattr(api, "opus_" + name)
        fn.argtypes, fn.restype = args, result
    return api


def receive(x, kbps, loss, *, align=False):
    """Encode every 20 ms packet, passing NULL to decode a missed packet.

    The speaker hears the incoming stream with the real codec delay. For
    outgoing transcript scoring, align the receiver to the source timeline
    by draining the codec and removing its declared lookahead.
    """
    frames = 2 * HOP
    if x.ndim != 1 or len(x) != frames * len(loss):
        raise ValueError("Expected one 20 ms mono block per loss flag")
    api = opus()
    err = ct.c_int()
    enc = api.opus_encoder_create(RATE, 2, 2048, ct.byref(err))  # OPUS_APPLICATION_VOIP
    if not enc:
        raise RuntimeError(f"Opus encoder error {err.value}")
    dec = None
    try:
        # OPUS_SET_BITRATE takes a single additional int.
        if api.opus_encoder_ctl(enc, 4002, ct.c_int(int(kbps) * 1000)):
            raise ValueError("Unsupported Opus bitrate")
        n = len(x)
        lookahead = ct.c_int()
        if align:
            # OPUS_GET_LOOKAHEAD takes a pointer to a signed 32-bit integer.
            if api.opus_encoder_ctl(enc, 4027, ct.byref(lookahead)) or lookahead.value < 0:
                raise RuntimeError("Cannot determine Opus encoder delay")
            padding = (lookahead.value + frames - 1) // frames
            x = np.pad(x, (0, padding * frames))
            loss = np.pad(loss, (0, padding))
        dec = api.opus_decoder_create(RATE, 2, ct.byref(err))
        if not dec:
            raise RuntimeError(f"Opus decoder error {err.value}")
        audio = np.repeat(x.astype("f"), 2).reshape(-1, frames, 2)
        out = np.empty_like(audio)
        packet = ct.create_string_buffer(4000)
        for src, dst, lost in zip(audio, out, loss, strict=True):
            count = api.opus_encode_float(enc, src.ctypes.data, frames, packet, len(packet))
            if count <= 0:
                raise RuntimeError(f"Opus encode error {count}")
            decoded = api.opus_decode_float(
                dec,
                None if lost else packet,
                0 if lost else count,
                dst.ctypes.data,
                frames,
                0,
            )
            if decoded != frames:
                raise RuntimeError(f"Unexpected Opus output length {decoded}")
        return out.reshape(-1, 2)[lookahead.value : lookahead.value + n].mean(axis=1)
    finally:
        if dec:
            api.opus_decoder_destroy(dec)
        api.opus_encoder_destroy(enc)


def speaker_switch(playback):
    """Mute the amplifier from 2 to 5 s. Loopback still sees the entire group call."""
    acoustic = playback.copy()
    fade = np.linspace(1, 0, HOP, dtype="f")[:, None]
    acoustic[2 * RATE - HOP : 2 * RATE] *= fade
    acoustic[2 * RATE : 5 * RATE] = 0
    acoustic[5 * RATE : 5 * RATE + HOP] *= fade[::-1]
    return acoustic


def group_sources(root, i, split):
    """Return both dialogue cues and the RNG to continue the same scenario."""
    rng = np.random.default_rng([{"group": 9041, "dev": 7057, "train": 7313}[split], i])
    events = conversations(root, split)
    path, turn = events[i % len(events) if split == "train" else i]
    others = [
        (p, t) for p, t in events if p != path and ("-en-" in p.name) == ("-en-" in path.name)
    ]
    second, cue = others[rng.integers(len(others))]
    return (path, turn), (second, cue), rng


def group_call(root, i, split="group", *, switch=False):
    """One labelled local reply plus a second, independent remote stream."""
    (path, turn), (second, cue), rng = group_sources(root, i, split)

    def excerpt(p, t):
        start = round(t["start_sec"] * RATE)
        offset = max(0, min(start - 3 * RATE, sf.info(p).frames - LENGTH))
        voices = read(p, offset, LENGTH)
        span = start - offset, min(LENGTH, round(t["end_sec"] * RATE) - offset)
        return voices.T, span

    (local, far), event = excerpt(path, turn)
    (_, other), _ = excerpt(second, cue)

    # Independent loss plus a two-packet burst around the reply on one
    # incoming stream. Both the speaker and its reference hear concealment.
    def decode(voice, burst):
        p = rng.choice([0.01, 0.03, 0.06])
        loss = rng.random(LENGTH // (2 * HOP)) < p
        if burst:
            packet = max(0, event[0] // (2 * HOP) - 1)
            loss[packet : packet + 2] = True
        return receive(level(voice, -19), rng.choice([32, 48, 64]), loss)

    a, b = decode(far, True), decode(other, False)
    # The second participant joins for part of the call. Pan voices in
    # opposite directions in the stereo speaker monitor.
    envelope = np.zeros(LENGTH, dtype="f")
    envelope[2 * RATE : 6 * RATE] = 1
    envelope[2 * RATE : 2 * RATE + HOP] = np.linspace(0, 1, HOP)
    envelope[6 * RATE - HOP : 6 * RATE] = np.linspace(1, 0, HOP)
    b *= envelope
    pan = rng.choice([0.35, 0.55, 0.80]) if split != "train" else rng.uniform(0.0, 0.95)
    playback = np.column_stack((a + pan * b, pan * a + b)).clip(-1, 1).astype("f")
    lag = rng.integers(80, 4800)
    acoustic = speaker_switch(playback) if switch else playback
    left = room(acoustic[:, 0], rng, lag, False)
    right = room(acoustic[:, 1], rng, lag + rng.integers(-32, 33), i % 3 == 0)
    echo = level(left + right, -23)
    ser = [-15, -10, -5, 0][i % 4] if split != "train" else rng.uniform(-18, 8)
    target = level(local, -23 + ser)
    noise = level(rng.standard_normal(LENGTH).astype("f"), -61)
    mic = echo + target + noise
    scale = 0.95 / max(0.95, np.max(abs(mic)))
    return Call(
        mic * scale,
        playback,
        target * scale,
        turn["kind"],
        int(rng.choice([1, 3, 5])),
        event,
    )
