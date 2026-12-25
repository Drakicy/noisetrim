"""Measure the response to a short voice at both polarities over identical speaker audio."""

import argparse
import csv
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import energy, joined_call, replay, test_binary, turn_edges
from calls import RATE, device_chat, device_sources
from scipy import signal


def portions(voice, event):
    """Use only the original local speech to locate the first and last 120 ms."""
    edges = turn_edges(event, voice)
    if not edges:
        raise ValueError("Silent reply")
    return {"reply": slice(*event), **edges}


def ratio_db(x, y):
    """Clamp the displayed ratio to ±100 dB, including exact cancellation."""
    return float(10 * np.log10(np.clip(x / max(y, 1e-20), 1e-10, 1e10)))


def decompose(voice, far, plus, minus, absent):
    """Decompose signed error without assuming the processor is linear.

    For y+ and y- define odd = (y+ - y-)/2 and even = (y+ + y-)/2.
    The mean squared error over both signs is the sum of the odd error
    relative to the reply and the energy of the even component. A change
    of open-mic leakage can contribute to either term.
    """
    sources = (voice, far, plus, minus, absent)
    if any(v.ndim != 1 or len(v) != len(voice) or not np.isfinite(v).all() for v in sources):
        raise ValueError("Expected finite aligned mono audio")
    strength = energy(voice)
    playback = energy(far)
    if strength <= 1e-10:
        raise ValueError("Missing voice energy")
    odd = (plus - minus) * 0.5
    even = (plus + minus) * 0.5
    gain = (odd @ voice) / strength
    other = energy(even)
    mismatch = energy(odd - voice)
    average = (energy(plus - voice) + energy(minus + voice)) * 0.5
    if not np.isclose(average, mismatch + other, rtol=2e-6, atol=1e-12):
        raise AssertionError("Inconsistent paired energy")
    stats = {
        "gain_db": ratio_db(max(0.0, gain) ** 2, 1.0),
        "odd_sdr_db": ratio_db(strength, mismatch),
        "paired_sdr_db": ratio_db(strength, average),
        "even_vs_voice_db": ratio_db(other, strength),
        "change_vs_voice_db": ratio_db(energy(even - absent), strength),
    }
    # The microphone recording contains loudspeaker sound plus device noise.
    # Restrict far-relative ratios to portions with measurable far audio.
    if playback > len(far) * 1.0e-10:
        stats.update(
            even_reduction_db=ratio_db(playback, other),
            far_reduction_db=ratio_db(playback, energy(absent)),
        )
    return stats


def replay_signs(call, runner, checkpoint=None, recovery=None):
    """Run three independent streams with identical gain, audio length and packet timing."""
    voice = call.target.astype("d")
    far = call.mic.astype("d") - voice
    scale = 0.96 / max(0.96, np.max(np.abs(far) + np.abs(voice)))
    voice *= scale
    far *= scale
    recordings = []
    highpass = signal.butter(2, 80, "high", fs=RATE, output="sos")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        playback = folder / "playback.wav"
        mic = folder / "microphone.wav"
        sf.write(playback, call.playback, RATE, subtype="FLOAT")
        for polarity in (1, -1, 0):
            source = far + voice * polarity
            sf.write(mic, source, RATE, subtype="FLOAT")
            stages = replay(runner, folder, mic, playback, call.batch, checkpoint, recovery)
            if stages.shape != (len(source), 3) or not np.isfinite(stages).all():
                raise ValueError("Bad replay length or invalid output")
            expected = signal.sosfilt(highpass, source)
            first = call.event[0]
            if not np.allclose(expected[first:], stages[first:, 0], atol=1e-4):
                raise ValueError("Mismatch in microphone timestamps")
            recordings.append(stages)
    voice = signal.sosfilt(highpass, voice)
    far = signal.sosfilt(highpass, far)
    return voice, far, recordings


def signed_scores(voice, far, recordings, regions):
    rows = []
    for portion, region in regions.items():
        for channel, stage in [(1, "aec"), (2, "out")]:
            result = decompose(
                voice[region], far[region], *(x[region, channel] for x in recordings)
            )
            rows.append(dict(portion=portion, stage=stage, **result))
    return rows


def measure(call, runner, checkpoint=None, recovery=None):
    voice, far, recordings = replay_signs(call, runner, checkpoint, recovery)
    return signed_scores(voice, far, recordings, portions(voice, call.event))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--held-out", action="store_true", help="Use the reserved 2023 calls")
    parser.add_argument("--join", action="store_true", help="Only 300 ms of preceding playback")
    parser.add_argument("--count", type=int, help="Limit the number of different speaker paths")
    parser.add_argument(
        "--activation-output", type=Path, help="Also test voice activation at three dBFS levels"
    )
    parser.add_argument(
        "--webrtc",
        action="store_true",
        help="Include WebRTC VAD mode 2 (requires webrtcvad-wheels)",
    )
    args = parser.parse_args()
    if args.webrtc and not args.activation_output:
        parser.error("--webrtc requires --activation-output")
    if args.activation_output:
        from activation import evaluate

        if args.webrtc:
            from importlib.util import find_spec

            if find_spec("webrtcvad") is None:
                parser.error("Install webrtcvad-wheels to include the WebRTC detector")
        if args.activation_output.resolve() == args.output.resolve():
            parser.error("Choose two distinct output paths")
    runner = args.runner or test_binary()
    sources = device_sources(args.data, final=args.held_out)
    count = len(sources) if args.count is None else args.count
    if not 1 <= count <= len(sources):
        parser.error(f"--count must be in [1, {len(sources)}]")
    with ExitStack() as stack:
        stream = stack.enter_context(args.output.open("x", encoding="utf-8", newline=""))
        extra = None
        if args.activation_output:
            extra = stack.enter_context(
                args.activation_output.open("x", encoding="utf-8", newline="")
            )
        writer = None
        activation_writer = None
        for i in range(2 * count):
            path, dialogue, turn = sources[i // 2]
            call = device_chat(args.data, i, final=args.held_out)
            if args.join:
                call = joined_call(call)
            meta = {
                "case": i,
                "device": path.stem,
                "dialogue": dialogue.stem,
                "turn_sec": turn["start_sec"],
                "lead_ms": call.event[0] // 48,
                "ser_db": (-12, -3)[i % 2],
                "packet_ms": 10 * call.batch,
            }
            voice, far, recordings = replay_signs(call, runner)
            regions = portions(voice, call.event)
            if extra is not None:
                for result in evaluate(voice, recordings, regions, webrtc=args.webrtc):
                    row = dict(**meta, **result)
                    if activation_writer is None:
                        activation_writer = csv.DictWriter(
                            extra, fieldnames=row.keys(), lineterminator="\n"
                        )
                        activation_writer.writeheader()
                    activation_writer.writerow(row)
                extra.flush()
            for result in signed_scores(voice, far, recordings, regions):
                row = dict(**meta, **result)
                if writer is None:
                    fields = [
                        *meta,
                        "portion",
                        "stage",
                        "gain_db",
                        "odd_sdr_db",
                        "paired_sdr_db",
                        "even_vs_voice_db",
                        "change_vs_voice_db",
                        "even_reduction_db",
                        "far_reduction_db",
                    ]
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()


if __name__ == "__main__":
    main()
