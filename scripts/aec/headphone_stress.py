"""Look for changes to a 48 kHz microphone with no acoustic echo path."""

import argparse
import csv
import tempfile
from itertools import permutations
from pathlib import Path

import numpy as np
import soundfile as sf
from benchmark import cases, replay, test_binary
from calls import LENGTH, RATE, level, read, speakers, voice


def samples(root, split, limit=None):
    """Pair independent utterances, including one person on both sides."""
    pool = speakers(root / "vctk", split)
    if any(len(s) < 2 for s in pool):
        raise ValueError("Need at least two recordings per VCTK talker")

    def indices(n):
        return range(min(n, limit) if limit else n)

    def packet(i):
        return (1, 5, 6)[i % 3]

    for i in indices(1024):
        rng = np.random.default_rng([6242, i])
        a, b = rng.choice(len(pool), size=2, replace=False)
        x = level(voice(pool[a], LENGTH, rng), -24.0)
        y = level(voice(pool[b], LENGTH, rng), -21.0)
        yield "different", i, packet(i), x, y

    for i in indices(256):
        rng = np.random.default_rng([6021, i])
        talker = pool[i % len(pool)]
        # Never put a copy of the exact same phrase in both tracks.
        x = level(voice(talker[::2], LENGTH, rng), -24.0)
        y = level(voice(talker[1::2], LENGTH, rng), -21.0)
        yield "same", i, packet(i), x, y

    # The first VCTK recordings include common reading passages. Match
    # indices so the two independent speakers can have similar cadence.
    def common(paths):
        name = paths[0].name.split("_")[0]
        return {
            i: p
            for i in range(1, 25)
            if (p := root / "vctk" / f"{name}_{i:03}_mic2.flac").is_file()
        }

    pairs = list(permutations(list(map(common, pool)), 2))
    for i in indices(len(pairs) * 8):
        a, b = pairs[i % len(pairs)]
        ids = sorted(a.keys() & b.keys())
        if len(ids) < 8:
            raise ValueError("Incomplete VCTK reading passages")
        rng = np.random.default_rng([62430, i])
        order = rng.permutation(ids)
        # Reuse the same RNG state to choose matching indices. Different
        # sentence lengths can naturally desynchronize the two tracks.
        x = level(voice([a[j] for j in order], LENGTH, np.random.default_rng(i)), -24.0)
        y = level(voice([b[j] for j in order], LENGTH, np.random.default_rng(i)), -21.0)
        yield "shared-prompt", i, packet(i), x, y

    year = "aec2022" if split == "dev" else "aec2023"
    files = [p for p in cases(root, year) if "nearend-singletalk" in p.name]
    if not files:
        raise ValueError(f"No {year} local-only recordings")
    for i in indices(128):
        p = files[i % len(files)]
        rng = np.random.default_rng([7012, i])
        x = read(p, rng.integers(0, max(1, sf.info(p).frames - LENGTH)), LENGTH)
        x = np.pad(x, (0, LENGTH - len(x)))
        y = level(voice(pool[i % len(pool)], LENGTH, rng), -21.0)
        yield "recorded", i, packet(i), x, y

    for i in indices(32):
        rng = np.random.default_rng([83457, i])
        a, b = rng.choice(len(pool), size=2, replace=False)
        x = level(voice(pool[a], LENGTH * 8, rng), -21.0)
        y = level(voice(pool[b], LENGTH * 8, rng), -20.0)
        yield "long", i, (1, 3, 5, 6)[i % 4], x, y


def run(args):
    runner = args.runner.resolve() if args.runner else test_binary()
    columns = ["scenario", "index", "batch", "seconds", "held_samples", "changed_samples", "peak"]
    changed = holds = seconds = 0
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with (
        args.output.open("x", encoding="utf-8", newline="") as out,
        tempfile.TemporaryDirectory() as d,
    ):
        writer = csv.writer(out)
        writer.writerow(columns)
        folder = Path(d)
        mic, ref = folder / "mic.wav", folder / "ref.wav"
        source = samples(args.data, args.split, args.limit)
        for n, (kind, i, batch, x, y) in enumerate(source, 1):
            sf.write(mic, x, RATE, subtype="FLOAT")
            sf.write(ref, y, RATE, subtype="FLOAT")
            stages = replay(runner, folder, mic, ref, batch, args.checkpoint, aec_only=True)
            aec, total = np.loadtxt(folder / "stages.wav.timing", delimiter=",", dtype=int).T
            np.testing.assert_array_equal(aec, total)
            difference = abs(stages[:, 1] - stages[:, 0])
            held, affected = aec.max(), np.count_nonzero(difference)
            writer.writerow([kind, i, batch, len(x) / RATE, held, affected, difference.max()])
            seconds += len(x) / RATE
            changed += int(affected > 0)
            holds += int(held > 0)
            if n % 64 == 0:
                out.flush()
                print(f"{n} calls, {changed} changed, {holds} held", flush=True)
    print(f"{n} calls, {seconds / 3600:.2f} hours, {changed} changed, {holds} held")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", choices=("dev", "test"), default="dev")
    cli.add_argument("--limit", type=int, help="Limit per scenario for a smoke test")
    cli.add_argument("--runner", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    run(args)
