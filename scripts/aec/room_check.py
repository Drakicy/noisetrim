"""Measure the local voice over a speaker-only recording of your room at 48 kHz."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import latency, replay, synthetic_metrics, test_binary
from calls import HOP, RATE, Call, read


def mixes(mic, playback, reply, at, ratios):
    """The isolated local reply is the only signal added to the recorded mic."""
    if mic.ndim != 1 or reply.ndim != 1:
        raise ValueError("Use a mono microphone and a mono reply")
    if playback.ndim != 1 and (playback.ndim != 2 or playback.shape[1] != 2):
        raise ValueError("Provide mono or stereo loopback")
    if len(mic) != len(playback) or len(mic) < RATE:
        raise ValueError("Use equal-length, synchronized mic and loopback tracks of at least 1 s")
    if not np.isfinite(at) or at < 0:
        raise ValueError("Invalid reply start time")
    start = round(at * RATE)
    end = start + len(reply)
    if len(reply) < HOP or end > len(mic):
        raise ValueError("The reply must last at least 10 ms and fit within the recording")
    if not np.isfinite(ratios).all() or any(abs(r) > 60 for r in ratios):
        raise ValueError("Choose finite voice-to-echo ratios between -60 and +60 dB")
    if any(np.max(abs(x)) > 1 for x in (mic, playback, reply)):
        raise ValueError("Keep the input samples within full scale")

    def rms(x):
        return float(np.mean(x.astype("d") ** 2) ** 0.5)

    voice, speaker = rms(reply), rms(mic[start:end])
    if min(voice, speaker, rms(playback)) < 1e-6:
        raise ValueError("Choose a non-silent reply and a segment with actual speaker playback")
    # Start with a control containing the unmodified room recording.
    yield "speaker", "", 1.0, None, mic, np.zeros_like(mic)
    for i, ratio in enumerate(ratios):
        local = np.zeros_like(mic)
        local[start:end] = reply * ((speaker / voice) * 10 ** (ratio / 20))
        mixed = mic + local
        scale = min(1.0, 0.98 / max(1e-8, float(np.max(abs(mixed)))))
        yield f"reply-{i + 1}", ratio, scale, (start, end), mixed * scale, local * scale


def check(args):
    playback = read(args.playback)
    examples = mixes(read(args.mic), playback, read(args.reply), args.at, args.ser_db)
    cases = list(examples)
    runner = args.runner or test_binary()
    args.output.mkdir(parents=True, exist_ok=False)
    ref = args.output / "playback.wav"
    sf.write(ref, playback, RATE, subtype="FLOAT")
    rows = []
    for name, ratio, scale, event, mic, near in cases:
        out = args.output / name
        out.mkdir()
        source = out / "input.wav"
        sf.write(source, mic, RATE, subtype="FLOAT")
        if event:
            sf.write(out / "local.wav", near, RATE, subtype="FLOAT")
        for ms in dict.fromkeys(args.batch_ms):
            call = Call(mic, playback, near, name, ms // 10, event)
            with tempfile.TemporaryDirectory(dir=out) as folder:
                tmp = Path(folder)
                stages = replay(runner, tmp, source, ref, call.batch)
                row = synthetic_metrics(call, stages, turn_details=True)
                rows.append(dict(input_ser_db=ratio, mix_scale=scale, **row, **latency(tmp)))
                for stage, x in zip(("mic", "aec", "out"), stages.T, strict=True):
                    sf.write(out / f"{ms}ms-{stage}.wav", x, RATE, subtype="FLOAT")

    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    print("case        batch     AEC far   output far   AEC voice   output voice   max extra")

    def score(row, key):
        return f"{row[key]:.2f}" if key in row else "-"

    for row in rows:
        print(
            f"{row['scenario']:<10} {row['batch_ms']:>3} ms"
            f" {score(row, 'aec_far_db'):>10} {score(row, 'out_far_db'):>12}"
            f" {score(row, 'aec_reply_db'):>11} {score(row, 'out_reply_db'):>14}"
            f" {score(row, 'extra_ms'):>9} ms"
        )
    print("Far reduction and reply gain are in dB. See", args.output / "scores.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mic", type=Path, help="Speaker-only raw microphone")
    cli.add_argument("playback", type=Path, help="Simultaneous digital speaker loopback")
    cli.add_argument("reply", type=Path, help="Isolated local speech, including natural pauses")
    cli.add_argument("output", type=Path, help="A new folder for the local audio and scores")
    cli.add_argument("--runner", type=Path, help="Prebuilt NoiseTrim library test executable")
    cli.add_argument("--at", type=float, default=3, help="Start of the reply in seconds")
    cli.add_argument("--ser-db", nargs="+", type=float, default=[-12, -3])
    cli.add_argument("--batch-ms", nargs="+", type=int, choices=range(10, 61, 10), default=[10, 50])
    check(cli.parse_args())
