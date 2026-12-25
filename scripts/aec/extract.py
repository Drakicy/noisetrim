"""Generate full-band training examples with the production linear canceller."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import test_binary
from calls import HOP, LENGTH, RATE, generate
from group import group_call

FRAMES = LENGTH // HOP
BANDS = 48
COLUMNS = 27  # 24 input features, local and interference powers, normalized cross term

CACHE = {"format": 3, "rate": RATE, "hop": HOP}
TRAINING = {"train": 3072, "field": 1024, "stereo": 512, "reply": 768}
DEVELOPMENT = 256


def splits(parser):
    parser.add_argument("--dev", type=int, default=DEVELOPMENT)
    for name, count in TRAINING.items():
        parser.add_argument(f"--{name}", type=int, default=count)


def init_cache(dest, teacher, clocked=False, offset=0):
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {
        **CACHE,
        "teacher": hashlib.sha256(teacher.read_bytes()).hexdigest() if teacher else None,
    }
    if clocked:
        metadata["clocked"] = True
    if offset:
        metadata["offset"] = offset
    manifest = dest / "cache.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError(f"Different cache settings in {dest}. Use a fresh directory.")
    elif any(dest.glob("*.np[yz]")):
        raise ValueError(f"Unversioned cache in {dest}. Use a fresh directory.")
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")


def store(path, rows):
    """Store powers in log space to keep half precision accurate for quiet replies."""
    records = rows.reshape(FRAMES, 2 + BANDS * COLUMNS)
    flags = records[:, :2]
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("Invalid training state flags")
    data = records[:, 2:].reshape(FRAMES, BANDS, COLUMNS).copy()
    data[..., 24:26] = np.log2(data[..., 24:26] + 1e-14)
    cached = data.astype(np.float16)
    if not np.isfinite(cached).all():
        raise ValueError(f"Bad example {path}")
    # Adjacent values of the same feature compress more effectively.
    np.savez_compressed(path, flags=flags.astype(bool), bands=cached.transpose(2, 0, 1))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        bands, flags = data["bands"], data["flags"]
    if bands.shape != (COLUMNS, FRAMES, BANDS) or flags.shape != (FRAMES, 2):
        raise ValueError(f"Unexpected training example shape in {path}")
    return bands.transpose(1, 2, 0), flags


def playback_batch(split, i, call):
    """Cover 10–60 ms deliveries independently of turn length, echo level and device."""
    if split in ("field", "reply"):
        # Real loopback recordings have no information about callback cadence.
        rng = np.random.default_rng([4821, int(split == "reply"), i])
        return int(rng.choice([1, 1, 1, 2, 3, 4, 5, 6]))
    return call.batch


def extract(root, runner, dest, split, i, teacher=None, clocked=False, offset=0):
    path = dest / f"{split}-{i:05}.npz"
    if path.exists():
        return
    # Keep the development conversations identical across training passes.
    if split != "dev":
        i += offset
    call = group_call(root, i, "train") if split == "stereo" else generate(root, split, i)
    # Playback has one or two channels. Only the last channel is a label.
    audio = np.column_stack((call.playback, call.mic, call.target))
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        wav, raw, tsv = tmp / "audio.wav", tmp / "features.bin", tmp / "manifest.tsv"
        sf.write(wav, audio, RATE, subtype="FLOAT")
        env = dict(os.environ, NOISETRIM_AEC_TRAIN=str(tsv))
        env.pop("NOISETRIM_AEC_TEACHER", None)
        if teacher:
            env["NOISETRIM_AEC_TEACHER"] = str(teacher)
        timing = f"\t{playback_batch(split, i, call)}" if clocked else ""
        tsv.write_text(f"{wav}\t{raw}{timing}\n")
        subprocess.run(
            [runner, "--ignored", "--exact", "dsp::echo::training::extract_features"],
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        store(tmp / "cache.npz", np.fromfile(raw, dtype="<f4"))
        (tmp / "cache.npz").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--runner", type=Path, help="Prebuilt Rust library test executable")
    parser.add_argument("output", type=Path)
    parser.add_argument("--teacher", type=Path, help="Frozen speech detector for filter feedback")
    parser.add_argument(
        "--clocked",
        action="store_true",
        help="Use the actual loopback packet clock and adaptive microphone tap",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Start each training split at this mixture index. Development always starts at zero.",
    )
    splits(parser)
    args = parser.parse_args()
    if args.workers < 1 or min(args.offset, args.dev, *(getattr(args, s) for s in TRAINING)) < 0:
        parser.error("Expected positive workers and nonnegative offsets and split sizes")
    args.runner = args.runner.resolve() if args.runner else test_binary()
    init_cache(args.output, args.teacher, args.clocked, args.offset)
    t = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for split in ("dev", *TRAINING):
            count = getattr(args, split)
            futures = [
                pool.submit(
                    extract,
                    args.data,
                    args.runner,
                    args.output,
                    split,
                    i,
                    args.teacher,
                    args.clocked,
                    args.offset,
                )
                for i in range(count)
            ]
            for j, future in enumerate(futures):
                future.result()
                if not (j + 1) % 100 or j + 1 == count:
                    print(split, j + 1, round(time.monotonic() - t, 1), flush=True)
