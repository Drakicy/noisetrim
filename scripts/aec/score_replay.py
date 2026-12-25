"""Score a local run of the small 48 kHz chat replay pack without the full corpora."""

import argparse
import csv
import re
from pathlib import Path

from benchmark import headphone_metrics, latency, report, synthetic_metrics
from calls import LENGTH, Call, read


def clip(root, name, *, playback=False):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix != ".wav":
        raise ValueError(f"Expected a relative WAV path inside the pack, got {name}")
    samples = read(path)
    if samples.shape != (LENGTH,) and not (playback and samples.shape == (LENGTH, 2)):
        raise ValueError(f"Wrong duration or channel count in {name}")
    return samples


def score(pack, run, split):
    with (pack / "cases.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if split == "all" or r["split"] == split]
    names = {r["name"] for r in rows}
    if (
        not names
        or len(names) != len(rows)
        or any(not re.fullmatch(r"[a-z0-9-]+", name) for name in names)
    ):
        raise ValueError("Missing or duplicate cases or unexpected characters in a case name")

    controls = {}
    results = {}
    for row in rows:
        name = row["name"]
        output = run / f"{name}.wav"
        if not output.is_file():
            raise ValueError(f"Missing {output}. Select the same split as replay.py")
        stages = read(output).astype("d")
        if stages.shape != (LENGTH, 3):
            raise ValueError(f"Expected three eight-second stage channels in {output}")
        packet = int(row["packet_ms"])
        if packet not in range(10, 61, 10):
            raise ValueError(f"Invalid packet size for {name}")
        meta = {
            "id": name,
            "split": row["split"],
            "scenario": row["scenario"],
            "batch_ms": packet,
        }
        if name in ("headphones", "headphones-silent"):
            controls[name] = stages
        else:
            event = None
            if row["start_sample"] or row["end_sample"]:
                event = int(row["start_sample"]), int(row["end_sample"])
            call = Call(
                clip(pack, row["mic"]),
                clip(pack, row["playback"], playback=True),
                clip(pack, row["target"]),
                row["scenario"],
                packet // 10,
                event,
            )
            meta.update(synthetic_metrics(call, stages, turn_details=True))
        results[name] = {**meta, **latency(run, output.name + ".timing")}

    if controls:
        if len(controls) != 2:
            raise ValueError("Expected both audible and silent playback in the headphone control")
        results["headphones"].update(
            headphone_metrics(controls["headphones"], controls["headphones-silent"])
        )
    return list(results.values())


def write_csv(rows, output):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path, help="Unpacked directory containing cases.csv")
    cli.add_argument("run", type=Path, help="Run directory printed by replay.py")
    cli.add_argument("--split", choices=("all", "development", "final"), default="all")
    cli.add_argument("--output", type=Path, help="Defaults to scores.csv in the run directory")
    args = cli.parse_args()
    values = score(args.pack, args.run, args.split)
    path = args.output or args.run / "scores.csv"
    write_csv(values, path)
    report(values)
    print(f"Saved {len(values)} schedules to {path}")
