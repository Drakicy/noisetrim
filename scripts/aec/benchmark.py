"""Measure both sides of echo control on replayed 48 kHz conversations."""

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from calls import (
    HOP,
    RATE,
    Call,
    conversations,
    device_chat,
    device_sources,
    generate,
    order,
    read,
    recordings,
)
from scipy import signal

WARMUP = 52 * HOP
WINDOW = 4 * HOP


def test_binary():
    result = subprocess.check_output(
        [
            "cargo",
            "test",
            "--lib",
            "--release",
            "--locked",
            "--no-run",
            "--message-format=json",
        ],
        text=True,
    )
    return Path(
        next(x["executable"] for x in map(json.loads, result.splitlines()) if x.get("executable"))
    )


def replay(
    runner,
    folder,
    mic,
    playback,
    batch,
    checkpoint=None,
    recovery=None,
    *,
    spectra=False,
    aec_only=False,
):
    out = folder / "stages.wav"
    manifest = folder / "input.tsv"
    manifest.write_text(f"{mic}\t{playback}\t{out}\t{batch}\n", encoding="utf-8")
    cmd = [
        runner,
        "--ignored",
        "--exact",
        "audio::echo_reference::replay::replay_calls",
    ]
    env = dict(os.environ, NOISETRIM_AEC_MANIFEST=str(manifest), NOISETRIM_AEC_TIMING="1")
    for key, value in [
        ("NOISETRIM_AEC_CHECKPOINT", checkpoint),
        ("NOISETRIM_AEC_RECOVERY", recovery),
        ("NOISETRIM_AEC_SPECTRA", 1 if spectra else None),
        ("NOISETRIM_AEC_ONLY", 1 if aec_only else None),
    ]:
        env.pop(key, None)
        if value is not None:
            env[key] = str(value)
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        env=env,
    )
    stages = read(out).astype("d")
    if stages.ndim != 2 or stages.shape[1] != 3:
        raise ValueError("Expected three time-aligned signals")
    return stages


def latency(folder, filename="stages.wav.timing"):
    # The unmodified 1.5 replay harness predates per-hop timing files.
    path = folder / filename
    if not path.exists():
        return {}
    timing = np.loadtxt(path, delimiter=",", ndmin=2, dtype=np.int64)
    if not len(timing) or timing.shape[1] != 2:
        raise ValueError(f"Expected two sample delays per hop in {path}")
    aec, pipeline = timing.T
    if np.any(aec < 0) or np.any(pipeline < aec):
        raise ValueError(f"Invalid sample delays in {path}")
    # Track incidence as well as peaks. One long hold can otherwise make an
    # entire conversation look as if it required additional buffering.
    extra = np.maximum(0, pipeline - 5 * HOP)
    return {
        "timed_hops": len(aec),
        "held_hops": int(np.count_nonzero(aec)),
        "extra_hops": int(np.count_nonzero(extra)),
        "mean_hold_ms": float(aec.mean()) * 1000 / RATE,
        "mean_extra_ms": float(extra.mean()) * 1000 / RATE,
        "hold_ms": float(aec.max()) * 1000 / RATE,
        "unheld_pct": 100 * np.mean(aec == 0),
        "delay_ms": float(pipeline.max()) * 1000 / RATE,
        "extra_ms": float(extra.max()) * 1000 / RATE,
        "hold_changes": int(np.count_nonzero(np.diff(aec))),
    }


def headphone_metrics(active, silent):
    """Same local microphone, with audible and silent headphone playback."""
    if not np.array_equal(active[:, 0], silent[:, 0]):
        raise ValueError("Mismatched microphone in headphone control")
    # AEC should be an identity. DPDFNet is allowed to suppress noise, so
    # compare its result against the same denoiser running with no playback.
    return {
        "aec_unchanged": int(np.array_equal(active[:, 0], active[:, 1])),
        "out_unchanged": int(np.array_equal(active[:, 2], silent[:, 2])),
    }


def db(x):
    return 10 * np.log10(np.maximum(1e-14, x))


def energy(x):
    return np.sum(x * x, axis=-1)


def projection(voice, echo, output):
    # Partial out the other known source. A loud echo must not count as voice.
    norm = np.maximum(energy(echo), 1e-14)
    v = voice - echo * np.expand_dims(np.sum(voice * echo, axis=-1) / norm, -1)
    return np.sum(v * output, axis=-1) / np.maximum(energy(v), 1e-14)


def joined_call(call):
    """Keep 300 ms of history before an interruption on a recorded speaker path."""
    # All device examples have the same 3 s lead-in. Dropping 270 hops
    # preserves the boundaries of every 10, 30, 50 and 60 ms delivery.
    start, end = call.event
    cut = 270 * HOP
    if start != 3 * RATE or cut % (call.batch * HOP):
        raise ValueError("Unexpected device turn or packet phase")
    return Call(
        call.mic[cut:],
        call.playback[cut:],
        call.target[cut:],
        f"join_{call.kind}",
        call.batch,
        (start - cut, end - cut),
    )


def turn_edges(event, near):
    """Find event edges from the reference voice alone, including during startup."""
    start, end = event
    if not 0 <= start < end <= len(near):
        raise ValueError("Invalid turn boundaries")
    v = near[start:end]
    samples = np.pad(v, (0, (-len(v)) % HOP))
    power = energy(samples.reshape(-1, HOP)) / HOP
    active = np.flatnonzero(power > max(power.max() * 0.001, 1e-10))
    if not len(active):
        return {}
    first = start + HOP * active[0]
    last = min(end, start + HOP * (active[-1] + 1))
    width = min(last - first, 12 * HOP)
    return {
        "onset": slice(first, first + width),
        "ending": slice(last - width, last),
    }


def turn_metrics(event, near, other, stages):
    segments = turn_edges(event, near)
    if not segments:
        return {}
    start, end = event
    v = near[start:end]
    width = segments["onset"].stop - segments["onset"].start
    results = {"edge_ms": 1000 * width / RATE}
    for label, region in segments.items():
        for stage, output in zip(("aec", "out"), stages.T[1:]):
            gain = projection(near[region], other[region], output[region])
            results[f"{stage}_{label}_db"] = 2 * db(max(1e-5, gain))

    # Full-band input can contain little energy above 8 kHz. Only score
    # such a band if the *desired* signal actually exercises it. Filter
    # every signal identically, with 100 ms of history to settle the IIR.
    history = min(start, 10 * HOP)
    region = slice(start - history, end)
    block = np.column_stack((near[region], other[region], stages[region, 1:]))
    for low, high in ((8000, 16000), (16000, 22000)):
        sos = signal.butter(6, (low, high), btype="bandpass", fs=RATE, output="sos")
        local, interference, aec, out = signal.sosfilt(sos, block, axis=0)[history:].T
        if energy(local) < max(1e-4 * energy(v), 1e-10 * len(v)):
            continue
        for stage, y in (("aec", aec), ("out", out)):
            gain = projection(local, interference, y)
            results[f"{stage}_voice_{low // 1000}_{high // 1000}_db"] = 2 * db(max(1e-5, gain))
    return results


def synthetic_metrics(call, stages, *, switch=False, turn_details=False):
    from pystoi import stoi

    # Match the default 80 Hz high-pass. No post-hoc cross-correlation or
    # best-lag search. Both measurement boundaries use the same timeline.
    near = signal.sosfilt(signal.butter(2, 80, "high", fs=RATE, output="sos"), call.target)
    mic = signal.sosfilt(signal.butter(2, 80, "high", fs=RATE, output="sos"), call.mic)
    check_from = min(WARMUP, call.event[0]) if call.event else WARMUP
    if not np.allclose(mic[check_from:], stages[check_from:, 0], atol=1e-4):
        raise ValueError("Mismatch between known and replayed microphone timelines")
    other = stages[:, 0] - near

    # Ignore the first 520 ms while the batched reference clock settles.
    def frames(x):
        length = (len(x) - WARMUP) // WINDOW * WINDOW
        return x[WARMUP : WARMUP + length].reshape(-1, WINDOW)

    voice, echo = frames(near), frames(other)
    s, e = energy(voice) / WINDOW, energy(echo) / WINDOW
    active = s > max(s.max() * 0.001, 1e-10)
    playing = e > max(e.max() * 0.001, 1e-9)
    both = active & playing
    far = ~active & playing & (s < e * 1e-5)
    result = {
        "scenario": call.kind,
        "batch_ms": 10 * call.batch,
        "overlap_ms": int(40 * both.sum()),
        "far_ms": int(40 * far.sum()),
    }
    if turn_details and call.event:
        result.update(turn_metrics(call.event, near, other, stages))
    if switch:
        # Allow 500 ms for the 100 ms propagation delay and 320 ms room tail.
        quiet = slice(5 * RATE // 2, 5 * RATE)
        delta = (stages[quiet, 0] - stages[quiet, 1]).reshape(-1, HOP)
        result["aec_muted_dry_pct"] = 100 * np.mean((delta == 0).all(axis=1))
        after = far & (np.arange(len(far)) * WINDOW + WARMUP >= 5 * RATE)
        result["return_far_ms"] = int(40 * after.sum())
    if both.sum() >= 5:
        result["ser_db"] = db(s[both].sum()) - db(e[both].sum())
    for name, output in zip(("aec", "out"), stages.T[1:]):
        y = frames(output)
        if switch:
            if energy(near[quiet]) > 1e-8:
                ratio = projection(near[quiet], other[quiet], output[quiet])
                result[name + "_muted_voice_db"] = 2 * db(max(1e-5, ratio))
            if after.sum() >= 5:
                result[name + "_return_db"] = db(e[after].sum() * WINDOW) - db(
                    energy(y[after]).sum()
                )
        if far.sum() >= 5:
            result[name + "_far_db"] = db(e[far].sum() * WINDOW) - db(energy(y[far]).sum())
        if both.sum() >= 5:
            v, r, w = voice[both], echo[both], y[both]
            gain = projection(v.ravel(), r.ravel(), w.ravel())
            result[name + "_voice_db"] = 2 * db(max(1e-5, gain))
            # Time-varying residual echo projected onto the known interference.
            # Energy averaging prevents opposite polarities cancelling out.
            leakage = projection(r, v, w)
            fraction = np.average(leakage**2, weights=e[both])
            result[name + "_overlap_reduction_db"] = -db(fraction)
            result[name + "_sdr_db"] = db(energy(v).sum()) - db(energy(w - v).sum())
            result[name + "_weak_pct"] = 100 * np.mean(projection(v, r, w) < 0.25)
            if active.sum() > 20:
                result[name + "_stoi"] = stoi(near[WARMUP:], output[WARMUP:], RATE)
        if call.event:
            sl = slice(*call.event)
            if energy(near[sl]) > 1e-8:
                result[name + "_reply_db"] = 2 * db(
                    max(1e-5, projection(near[sl], other[sl], output[sl]))
                )
    return result


@lru_cache(maxsize=1)
def estimator(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def aecmos(path, kind, ref, mic, processed):
    """48 kHz scenario-based AECMOS v1, following Microsoft's local scorer."""
    import librosa

    def features(x, flag):
        m = librosa.feature.melspectrogram(
            y=x[: 20 * RATE], sr=RATE, n_fft=1537, hop_length=768, n_mels=160
        )
        extra = np.zeros((40, 160), dtype="f")
        extra[:20] = flag
        return np.vstack((librosa.power_to_db(m, ref=np.max).T / 40 + 1, extra))

    session = estimator(path)
    ref_features = features(ref, kind != "nearend-singletalk")
    mic_features = features(mic, kind != "farend-singletalk")
    result = {}
    for name, output in zip(("aec", "out"), processed.T):
        batch = np.stack((ref_features, mic_features, features(output.astype("f"), 1)))
        inputs = {
            session.get_inputs()[0].name: batch[None].astype("f"),
            "h0": np.zeros((4, 1, 96), "f"),
        }
        echo, other = session.run(None, inputs)[0].ravel()
        if kind != "nearend-singletalk":
            result[name + "_echo_mos"] = float(echo)
        if kind != "farend-singletalk":
            result[name + "_other_mos"] = float(other)
    return result


def retention(stages):
    """Report severe attenuation on mic-active 20 ms frames, including echo.

    A microphone is a mixture. This flags a muted output and cannot by
    itself distinguish removed echo from removed speech.
    """
    n = len(stages) // (2 * HOP)
    blocks = stages[: n * 2 * HOP].T.reshape(3, n, 2 * HOP)
    mic, aec, out = energy(blocks) / (2 * HOP)
    active = mic > max(1e-8, mic.max() * 0.001)
    if not active.any():
        return {}
    return {
        name + "_quiet_pct": 100 * np.mean(power[active] < 0.01 * mic[active])
        for name, power in (("aec", aec), ("out", out))
    }


def recorded_metrics(path, ref, stages, model):
    n = len(stages)
    kind = path.parent.name
    result = {"scenario": kind, "moving": "with-movement" in path.name}
    # Warm up on the entire recording, then score the rated segment.
    start = 0
    if kind == "doubletalk":
        start = n - (n // 3 if "2023" in path.parent.parent.name else (n - 15 * RATE) // 2)
    if kind == "farend-singletalk":
        start = n // 2
        dry, aec, out = stages[start:].T
        early = stages[:RATE]
        for j, name in enumerate(("aec", "out"), 1):
            result[name + "_first_second_db"] = db(energy(early[:, 0])) - db(energy(early[:, j]))
        result["aec_far_db"] = db(energy(dry)) - db(energy(aec))
        result["out_far_db"] = db(energy(dry)) - db(energy(out))
    if kind == "nearend-singletalk":
        result["aec_unchanged"] = int(np.array_equal(stages[:, 0], stages[:, 1]))
    if kind != "farend-singletalk":
        result.update(retention(stages[start:]))
    if model:
        result.update(
            aecmos(
                model,
                kind,
                read(ref, start, n - start),
                read(path, start, n - start),
                stages[start:, 1:],
            )
        )
    return result


def evaluate(case, args):
    with tempfile.TemporaryDirectory(dir=args.csv.parent) as tmp:
        folder = Path(tmp)
        if isinstance(case, Path):
            ref = case.with_name(case.name.replace("_mic.wav", "_lpb.wav"))
            stages = replay(args.runner, folder, case, ref, 1, args.checkpoint, args.recovery)
            row = recorded_metrics(case, ref, stages, args.aecmos)
            return {"id": case.stem, **row, **latency(folder)}
        split = "test" if args.suite == "natural" else "dev"
        headphones = args.suite.startswith("headphones")
        switch = args.suite.startswith("switches")
        if args.suite in ("group", "group-dev") or headphones or switch:
            from group import group_call

            group_split = "dev" if args.suite.endswith("-dev") else "group"
            call = group_call(args.data, case, group_split, switch=switch)
        elif args.suite in ("long", "long-dev"):
            from long_turns import long_call

            call = long_call(args.data, case, "dev" if args.suite.endswith("-dev") else "test")
        elif args.suite in ("measured", "brief"):
            from measured import measured_call

            call = measured_call(args.data, case, brief=args.suite == "brief")
        elif args.suite in ("devices", "recorded-replies"):
            call = device_chat(args.data, case, final=args.suite == "recorded-replies")
            if getattr(args, "join", False):
                call = joined_call(call)
        else:
            call = generate(args.data, split, case)
        mic, ref = folder / "mic.wav", folder / "playback.wav"
        sf.write(mic, call.target if headphones else call.mic, RATE, subtype="FLOAT")
        sf.write(ref, call.playback, RATE, subtype="FLOAT")
        stages = replay(args.runner, folder, mic, ref, call.batch, args.checkpoint, args.recovery)
        if headphones:
            control = folder / "control"
            control.mkdir()
            quiet = control / "silent.wav"
            sf.write(quiet, np.zeros_like(call.playback), RATE, subtype="FLOAT")
            silent = replay(
                args.runner,
                control,
                mic,
                quiet,
                call.batch,
                args.checkpoint,
                args.recovery,
            )
            row = {
                "scenario": call.kind,
                "batch_ms": 10 * call.batch,
                **headphone_metrics(stages, silent),
            }
        else:
            row = synthetic_metrics(
                call, stages, switch=switch, turn_details=getattr(args, "turn_details", False)
            )
            timing = folder / "stages.wav.timing"
            if switch and timing.exists():
                held = np.loadtxt(timing, delimiter=",", ndmin=2, dtype=int)[:, 0]
                row["muted_hold_ms"] = float(held[400:500].max()) * 1000 / RATE
        if getattr(args, "visqol", False):
            from long_turns import quality

            row.update(quality(call, stages))
        if args.listen:
            out = args.listen / f"{args.suite}-{case:04}"
            out.mkdir(parents=True, exist_ok=True)
            # Keep original relative levels for meaningful comparisons.
            for name, x in zip(
                ("playback", "local", "mic", "aec", "out"),
                (call.playback, call.target, *stages.T),
                strict=True,
            ):
                sf.write(out / f"{name}.wav", x, RATE, subtype="FLOAT")
        return {"id": str(case), **row, **latency(folder)}


def cases(root, suite):
    if suite in ("long", "long-dev"):
        from long_turns import COUNT

        return list(range(COUNT))
    if suite == "brief":
        from brief import clips

        return list(range(2 * len(clips())))
    if suite == "measured":
        from measured import responses

        return list(range(2 * len(responses(root))))
    if suite in (
        "group",
        "group-dev",
        "headphones",
        "headphones-dev",
        "switches",
        "switches-dev",
    ):
        return list(range(len(conversations(root, "dev" if suite.endswith("-dev") else "group"))))
    if suite == "chat":
        return [4 * i for i in range(len(conversations(root, "dev")))]
    if suite == "rooms":
        return [i for i in range(192) if i % 4]
    if suite == "natural":
        return list(range(400))
    if suite in ("devices", "recorded-replies"):
        return list(range(2 * len(device_sources(root, final=suite == "recorded-replies"))))
    if suite == "aec2022":
        return recordings(root, "dev")
    return sorted(
        (root / "datasets" / "blind_test_set_icassp2023").glob("*/*_mic.wav"),
        key=lambda p: order(p.name),
    )


def report(rows):
    for group in sorted({r["scenario"] for r in rows}):
        sample = [r for r in rows if r["scenario"] == group]
        print(group, len(sample))
        for key in sorted({k for r in sample for k in r if k.startswith(("aec_", "out_"))}):
            values = [r[key] for r in sample if key in r]
            reducer = np.median if key.endswith("_db") else np.mean
            print(f"  {key:22} {reducer(values):7.3f}  n={len(values)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "suite",
        choices=[
            "chat",
            "group",
            "group-dev",
            "headphones",
            "headphones-dev",
            "switches",
            "switches-dev",
            "measured",
            "brief",
            "rooms",
            "natural",
            "long",
            "long-dev",
            "devices",
            "recorded-replies",
            "aec2022",
            "aec2023",
        ],
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--runner", type=Path, help="Prebuilt Rust library test executable")
    parser.add_argument("--checkpoint", type=Path, help="Override the model in offline replay only")
    parser.add_argument(
        "--recovery", type=Path, help="Override the post-denoiser model during replay"
    )
    parser.add_argument("--aecmos", type=Path, help="Microsoft Run_1668423760_Stage_0.onnx")
    parser.add_argument("--listen", type=Path, help="Save separate 48 kHz WAVs for synthetic cases")
    parser.add_argument(
        "--turn-details", action="store_true", help="Score reply edges and high bands"
    )
    parser.add_argument("--join", action="store_true", help="Connect 300 ms before the reply")
    parser.add_argument(
        "--visqol", action="store_true", help="Score 48 kHz long turns in audio mode"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.listen and args.suite.startswith("aec"):
        parser.error("--listen is for simulated calls only")
    if args.join and args.suite not in ("devices", "recorded-replies"):
        parser.error("--join needs a mixed recorded loudspeaker test")
    if args.visqol and args.suite not in ("long", "long-dev"):
        parser.error("--visqol requires the long or long-dev suite")
    if args.turn_details and args.suite not in (
        "long",
        "long-dev",
        "chat",
        "devices",
        "group-dev",
        "group",
        "recorded-replies",
        "measured",
        "brief",
    ):
        parser.error("--turn-details needs annotated local replies")
    if args.workers <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Expected positive workers and limit")
    args.runner = args.runner.resolve() if args.runner else test_binary()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    inputs = cases(args.data, args.suite)[: args.limit]
    if not inputs:
        parser.error("No recordings found")
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda x: evaluate(x, args), inputs))
    keys = sorted(set().union(*(row.keys() for row in results)) - {"id", "scenario"})
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "scenario", *keys])
        writer.writeheader()
        writer.writerows(results)
    report(results)
