"""One complete, isolated local reply per held-out Chorus-Duplex dialogue."""

import csv
import hashlib
import tempfile
from functools import lru_cache
from pathlib import Path

import soundfile as sf
from calls import RATE


@lru_cache(maxsize=1)
def clips():
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        return tuple(csv.DictReader(stream))


def filename(root, row):
    return root / "brief" / (row["dialogue_id"] + ".flac")


def check(row, pcm):
    expected = int(row["end_sample"]) - int(row["start_sample"])
    digest = hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
    if pcm.ndim != 1 or len(pcm) != expected or digest != row["pcm16_sha256"]:
        raise ValueError(f"Wrong reply audio for {row['dialogue_id']}")


def samples(root, row):
    pcm, rate = sf.read(filename(root, row), dtype="int16")
    if rate != RATE:
        raise ValueError("Expected a 48 kHz reply")
    check(row, pcm)
    return pcm.astype("f") / 32768


def prepare(root, row, url, download):
    path = filename(root, row)
    if path.exists():
        samples(root, row)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / path.name
        download(f"{url}/audio/{path.name}", source)
        a, b = int(row["start_sample"]), int(row["end_sample"])
        x, rate = sf.read(source, dtype="int16", start=a, stop=b)
        if rate != RATE or x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Expected the original stereo 48 kHz dialogue")
        check(row, x[:, 0])
        clip = Path(tmp) / "cut.flac"
        sf.write(clip, x[:, 0], RATE, subtype="PCM_16")
        clip.replace(path)


def labelled(root):
    # The source timeline check for overlapping local speakers is done when
    # selecting the manifest. Each stored clip contains the entire turn.
    for i, row in enumerate(clips()):
        length = int(row["end_sample"]) - int(row["start_sample"])
        for case in (2 * i, 2 * i + 1):
            yield (
                case,
                filename(root, row),
                {
                    "text": row["text"],
                    "start_sec": 0.0,
                    "end_sec": length / RATE,
                },
            )
