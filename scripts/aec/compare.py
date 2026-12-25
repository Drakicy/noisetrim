"""Paired changes with resampling by primary conversation or recording ID."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from calls import conversations, device_id, device_sources

SUITES = (
    "chat",
    "rooms",
    "devices",
    "recorded-replies",
    "group",
    "group-dev",
    "headphones",
    "headphones-dev",
    "switches",
    "switches-dev",
    "measured",
    "brief",
    "natural",
    "long",
    "long-dev",
    "aec2022",
    "aec2023",
)


def read_rows(path):
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["id"]
            if not key or key in out:
                raise ValueError(f"{path} has a missing or duplicate ID {key}")
            out[key] = row
    if not out:
        raise ValueError(f"{path} is empty")
    return out


def pairs(before, after):
    if before.keys() != after.keys():
        raise ValueError("Unmatched case IDs")
    for key in before:
        a, b = before[key], after[key]
        for col in (
            "scenario",
            "batch_ms",
            "moving",
            "overlap_ms",
            "far_ms",
            "return_far_ms",
            "edge_ms",
        ):
            if a.get(col) != b.get(col):
                raise ValueError(f"Mismatched {col} for {key}")
        yield key, a, b


def groups(data, suite, key, scenario, crossed=False):
    """The cluster is the primary source. Other speakers can repeat across clusters."""
    if suite.startswith("aec"):
        return device_id(Path(key)), [scenario]
    idx = int(key)
    category = ["all", scenario]
    if suite in (
        "chat",
        "group",
        "group-dev",
        "headphones",
        "headphones-dev",
        "switches",
        "switches-dev",
    ):
        split = "group" if suite in ("group", "headphones", "switches") else "dev"
        i = idx // 4 if suite == "chat" else idx
        path, _ = conversations(data, split)[i]
        return path.stem, [*category, "English" if "-en-" in path.name else "Mandarin"]
    if suite in ("measured", "brief"):
        from measured import events, responses

        room = responses(data)[idx // 2].split("/")[0]
        source = (room, events(data)[idx // 2][0].stem) if crossed else room
        return source, category
    if suite in ("devices", "recorded-replies"):
        sources = device_sources(data, final=suite == "recorded-replies")
        mic, dialogue, _ = sources[idx // 2]
        if suite == "recorded-replies":
            category.append("moving" if "movement" in mic.name else "stationary")
        source = device_id(mic)
        return ((source, dialogue.stem) if crossed else source), category
    if suite in ("long", "long-dev"):
        return (idx % 12) // 3, category  # local VCTK talker
    if suite == "natural":
        return idx % 4, ["all", f"recording-{idx % 4}"]
    # Rooms vary independently by simulation seed but reuse speakers.
    return idx, category


def measures(row):
    values = {}
    for key, raw in row.items():
        if not raw or not key.startswith(("aec_", "out_")):
            continue
        x = float(raw)
        if not np.isfinite(x):
            raise ValueError(f"Nonfinite {key} for {row['id']}")
        values[key] = x
        if key.endswith(("_reply_db", "_onset_db", "_ending_db")):
            # Measure both the level and the frequency of severe losses.
            values[key.removesuffix("_db") + "_loss6_pct"] = 100.0 * (x < -6)
            values[key.removesuffix("_db") + "_abs_error_db"] = abs(x)
    for prefix in ("aec_", "out_"):
        voice, echo = prefix + "voice_db", prefix + "overlap_reduction_db"
        if voice in values and echo in values:
            # One number per mixture, before aggregating. Match the -100 dB
            # floor on the voice gain so silence has zero improvement.
            values[prefix + "ser_improvement_db"] = values[voice] + min(values[echo], 100.0)
    return values


def cluster_weights(axes, draws, rng):
    """Copies of each case, using independent draws on each source axis."""
    while draws:
        size = min(256, draws)
        weights = 1
        for clusters, assignment in axes:
            n = len(clusters)
            ids = rng.integers(n, size=(size, n))
            ids += np.arange(size)[:, None] * n
            counts = np.bincount(ids.ravel(), minlength=n * size).reshape(size, n)
            weights = weights * counts[:, assignment]
        # A sparse pairing can have no observations at sampled intersections.
        if len(axes) > 1:
            weights = weights[np.any(weights, axis=1)]
        if len(weights):
            yield weights
            draws -= len(weights)


def resampled(values, weights, reducer, units):
    if reducer is np.mean:
        return (weights @ values) / (weights @ units)
    if reducer is not np.median:
        raise ValueError("Expected mean or median")
    # A sampled dialogue may contain many more events than its neighbours.
    # Find the two middle ranks without padding variable-length lists.
    order = values.argsort()
    cumulative = weights[:, order].cumsum(axis=1)
    length = cumulative[:, -1:]
    first = (cumulative <= (length - 1) // 2).sum(axis=1)
    second = (cumulative <= length // 2).sum(axis=1)
    return (values[order[first]] + values[order[second]]) / 2


def paired_stats(rows, reducer, draws, rng, units=None):
    names, a, b = zip(*rows)
    a, b = np.asarray(a, float), np.asarray(b, float)
    labels = zip(*names, strict=True) if isinstance(names[0], tuple) else (names,)
    axes = [np.unique(axis, return_inverse=True) for axis in labels]
    if units is None:
        units = np.ones_like(a)
        old, new = reducer(a), reducer(b)
    else:
        units = np.asarray(units, float)
        if reducer is not np.mean or units.shape != a.shape or np.any(units <= 0):
            raise ValueError("Expected a positive denominator for each observation")
        old, new = a.sum() / units.sum(), b.sum() / units.sum()
    result = {
        "n": len(a),
        "clusters": len(axes[0][0]),
        "before": old,
        "after": new,
        "delta": new - old,
    }
    if len(axes) > 1:
        result["other_clusters"] = len(axes[1][0])
    # With just four natural conversations show all four results separately.
    if any(len(clusters) < 10 for clusters, _ in axes) or draws == 0:
        return result
    # Sample the same source IDs on both sides. A difference of medians
    # generally differs from the median of the individual differences.
    delta = np.concatenate(
        [
            resampled(b, weights, reducer, units) - resampled(a, weights, reducer, units)
            for weights in cluster_weights(axes, draws, rng)
        ]
    )
    result["low"], result["high"] = np.quantile(delta, (0.025, 0.975))
    return result


def compare(data, suite, before, after, draws, crossed=False):
    table = defaultdict(list)
    for key, a, b in pairs(before, after):
        source, labels = groups(data, suite, key, a["scenario"], crossed)
        old, new = measures(a), measures(b)
        if old.keys() != new.keys():
            raise ValueError(f"Mismatched eligible metrics for {key}")
        for label in labels:
            for field in old:
                table[label, field].append((source, old[field], new[field]))
    for (group, metric), rows in sorted(table.items()):
        reducer = np.median if metric.endswith("_db") else np.mean
        rng = np.random.default_rng(8149)
        stats = paired_stats(rows, reducer, draws, rng)
        yield dict(suite=suite, group=group, metric=metric, **stats)


def compare_recognition(data, suite, before, after, draws, crossed=False):
    """Word/character error rates. Cluster by the source of the local speech."""
    from recognition import labelled_turns

    dialogues = {str(i): path.stem for i, path, _ in labelled_turns(data, suite)}
    table = defaultdict(list)
    for key, a, b in pairs(before, after):
        for field in ("language", "units", "local", "mic"):
            if a[field] != b[field]:
                raise ValueError(f"Mismatched {field} for {key}")
        language = a["language"]
        if language not in ("en", "zh"):
            raise ValueError(f"Unknown language {language}")
        source = dialogues[key]
        if crossed and suite == "brief":
            from measured import responses

            source = (source, responses(data)[int(key) // 2].split("/")[0])
        elif crossed:
            mic = device_sources(data, final=True)[int(key) // 2][0]
            source = (source, device_id(mic))
        for stage in ("local", "mic", "aec", "out"):
            table[language, stage].append((source, int(a[stage]), int(b[stage]), int(a["units"])))
    for (language, stage), values in sorted(table.items()):
        metric = "wer" if language == "en" else "cer"
        rows = [(source, 100 * x, 100 * y) for source, x, y, _ in values]
        units = [length for _, _, _, length in values]
        stats = paired_stats(rows, np.mean, draws, np.random.default_rng(8149), units)
        yield dict(
            suite=suite,
            group=language,
            metric=f"{stage}_{metric}_pct",
            units=sum(units),
            **stats,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--recognition", action="store_true", help="Compare recognition.py CSVs")
    parser.add_argument(
        "--crossed", action="store_true", help="Resample both reply dialogues and devices or rooms"
    )
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("Expected nonnegative draws")
    if args.recognition and args.suite not in ("chat", "group", "recorded-replies", "brief"):
        parser.error("No annotated transcripts for that suite")
    if args.crossed and args.suite not in ("devices", "recorded-replies", "measured", "brief"):
        parser.error("This suite does not cross local replies with devices or rooms")
    compare_runs = compare_recognition if args.recognition else compare
    rows = list(
        compare_runs(
            args.data,
            args.suite,
            read_rows(args.before),
            read_rows(args.after),
            args.draws,
            args.crossed,
        )
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "suite",
                "group",
                "metric",
                "n",
                "clusters",
                *(["other_clusters"] if args.crossed else []),
                *(["units"] if args.recognition else []),
                "before",
                "after",
                "delta",
                "low",
                "high",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
