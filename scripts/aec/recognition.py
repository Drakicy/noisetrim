"""Measure word/character loss on complete overlapping replies using local ASR."""

import argparse
import csv
import json
import re
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import joined_call, replay, test_binary
from calls import HOP, RATE, conversations, device_chat, device_sources, generate


def loss_trace(suite, case):
    """Keep the network trace fixed when only the level of a reply changes."""
    return case // 2 if suite in ("brief", "recorded-replies") else case


def uplink(x, case, mode):
    """Simulate sending the whole call so the encoder sees the real speech onset."""
    from group import receive

    if mode not in ("opus", "opus-loss") or x.ndim != 1 or len(x) == 0:
        raise ValueError("Expected a complete mono signal and an Opus transport mode")
    frame = 2 * HOP
    pcm = np.pad(np.clip(x, -1.0, 1.0), (0, -len(x) % frame))
    # Exactly the same network trace for local, microphone, AEC and denoiser,
    # and for all compared builds. No activity or turn label controls loss.
    rng = np.random.default_rng([81297, case])
    loss = rng.random(len(pcm) // frame) < (0.02 if mode == "opus-loss" else 0)
    return receive(pcm, 48, loss, align=True)[: len(x)]


def labelled_turns(root, suite):
    """Look up transcripts without sending any text to the echo canceller."""
    if suite == "brief":
        from brief import labelled

        yield from labelled(root)
    elif suite == "recorded-replies":
        for i, (_, path, turn) in enumerate(device_sources(root, final=True)):
            for case in (2 * i, 2 * i + 1):
                yield case, path, turn
    else:
        for i, (path, turn) in enumerate(
            conversations(root, "group" if suite == "group" else "dev")
        ):
            yield (i if suite == "group" else 4 * i), path, turn


def edit_distance(text, hypothesis):
    """Levenshtein edits including substitutions, deletions and insertions."""
    row = list(range(len(hypothesis) + 1))
    for i, a in enumerate(text, 1):
        next_row = [i]
        for j, b in enumerate(hypothesis, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


def single_speaker(turn, timeline):
    """The local channel can contain two people answering simultaneously."""
    return all(
        other == turn
        or other["speaker"] == "assistant"
        or round(other["start_sec"] * RATE) >= round(turn["end_sec"] * RATE)
        or round(other["end_sec"] * RATE) <= round(turn["start_sec"] * RATE)
        for other in timeline
    )


def score(args):
    import sherpa_onnx
    from opencc import OpenCC

    @lru_cache(maxsize=1)
    def recognizer(language):
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(args.model / "model.int8.onnx"),
            tokens=str(args.model / "tokens.txt"),
            num_threads=args.threads,
            language=language,
            use_itn=False,
        )

    zh = OpenCC("t2s")

    def tokens(text, language):
        text = unicodedata.normalize("NFKC", text).casefold()
        if language == "en":
            return re.findall("[a-z0-9]+", re.sub("['’]", "", text))
        return [c for c in zh.convert(text) if c.isalnum()]

    def recognize(x, language):
        # Identical 200 ms silence on either side keeps the decoder
        # from dropping words at the boundary of a short utterance.
        # The external metric handles its own feature sample rate.
        model = recognizer(language)
        stream = model.create_stream()
        stream.accept_waveform(RATE, np.pad(x.astype("f"), RATE // 5))
        model.decode_stream(stream)
        return tokens(stream.result.text, language)

    for case, path, turn in list(labelled_turns(args.data, args.suite))[: args.limit]:
        if args.suite != "brief":
            timeline = json.loads(path.with_suffix(".timeline.json").read_text(encoding="utf-8"))
            if not single_speaker(turn, timeline):
                continue
        if args.suite == "brief":
            from measured import measured_call

            call = measured_call(args.data, case, brief=True)
        elif args.suite == "recorded-replies":
            call = device_chat(args.data, case, final=True)
            if args.join:
                call = joined_call(call)
        elif args.suite == "group":
            from group import group_call

            call = group_call(args.data, case)
        else:
            call = generate(args.data, "dev", case)
        start, end = call.event
        length = round(turn["end_sec"] * RATE) - round(turn["start_sec"] * RATE)
        if end - start != length:
            # Avoid penalizing the recognizer for words outside the crop.
            continue
        language = "en" if "-en-" in path.name else "zh"
        target = tokens(turn["text"], language)
        with tempfile.TemporaryDirectory(dir=args.csv.parent) as tmp:
            folder = Path(tmp)
            mic, ref = folder / "mic.wav", folder / "playback.wav"
            sf.write(mic, call.mic, RATE, subtype="FLOAT")
            sf.write(ref, call.playback, RATE, subtype="FLOAT")
            stages = replay(
                args.runner, folder, mic, ref, call.batch, args.checkpoint, args.recovery
            )
        row = {"id": case, "language": language, "scenario": call.kind, "units": len(target)}
        for name, x in zip(("local", "mic", "aec", "out"), (call.target, *stages.T), strict=True):
            if args.uplink:
                x = uplink(x, loss_trace(args.suite, case), args.uplink)
            hypothesis = recognize(x[start:end], language)
            row[name] = edit_distance(target, hypothesis)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path, help="Local SenseVoiceSmall ONNX directory")
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--suite", choices=["chat", "group", "recorded-replies", "brief"], default="chat"
    )
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--join", action="store_true", help="Connect 300 ms before the recorded-device reply"
    )
    parser.add_argument(
        "--uplink",
        choices=["opus", "opus-loss"],
        help="Send each track through 48 kb/s Opus before ASR, optionally with 2 percent loss",
    )
    parser.add_argument("--limit", type=int, help="Limit input events before checking completeness")
    args = parser.parse_args()
    if args.join and args.suite != "recorded-replies":
        parser.error("--join requires --suite recorded-replies")
    args.runner = args.runner.resolve() if args.runner else test_binary()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["id", "language", "scenario", "units", "local", "mic", "aec", "out"]
        )
        writer.writeheader()
        for row in score(args):
            writer.writerow(row)
            stream.flush()
            rows.append(row)
    for lang in ("en", "zh"):
        group = [r for r in rows if r["language"] == lang]
        units = sum(r["units"] for r in group)
        if units:
            print(lang, len(group), "replies", units, "words" if lang == "en" else "characters")
            for key in ["local", "mic", "aec", "out"]:
                print(key, f"{100 * sum(r[key] for r in group) / units:.2f}% error")
