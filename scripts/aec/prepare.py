"""Opt-in downloads for NoiseTrim's 48 kHz chat tests and training recipe."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import quote

import soundfile as sf
from calls import RATE, dialogue_ids, local_recordings, recordings

HF = "https://huggingface.co/datasets"
CHORUS = f"{HF}/BiggestWave/Chorus-Duplex/resolve/098c8e016f3dd36b2dcfdaff9de4d1aac978a462"
BOXLY = f"{HF}/BoxlyX/English_Natural_Conversation_ASR_STT/resolve/69fb1b784de4ba9144e49403d3235ea3b3e72ebb"
VCTK = f"{HF}/humanify/vctk/resolve/99d29e6b08cccd11306f2d8dbb85433602912308"
MS_REV = "8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac"
MODEL = "AECMOS/AECMOS_local/Run_1668423760_Stage_0.onnx"


def download(url, out, digest=None, size=None):
    """Check a pinned file before publishing it. Range large VCTK archives."""

    def valid(path):
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            return False
        if digest:
            with path.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == digest
        return path.stat().st_size > 0

    if not valid(out):
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp) / out.name
            curl = ["curl", "-fsSL", "--retry", "4", "--max-time", "180"]
            if size and size > 256 * 1024**2:
                with path.open("wb") as stream:
                    chunk = 32 * 1024**2
                    for start in range(0, size, chunk):
                        end = min(start + chunk, size) - 1
                        data = subprocess.check_output(curl + ["--range", f"{start}-{end}", url])
                        if len(data) != end - start + 1:
                            raise ValueError(f"Bad range response for {out}")
                        stream.write(data)
            else:
                subprocess.run(curl + ["-o", path, url], check=True)
            if not valid(path):
                raise ValueError(f"File verification failed for {out}")
            path.replace(out)
    if out.suffix in {".wav", ".flac"}:
        audio = sf.info(out)
        if audio.samplerate != RATE or audio.frames <= 0:
            raise ValueError(f"Expected 48 kHz audio in {out}")


def chat(root, suites, pool):
    folder = root / "chat"
    download(
        f"{CHORUS}/annotations.jsonl",
        folder / "annotations.jsonl",
        "5fca070ce05c3f5e9235e19b453c9b52e5997245954aab9f0f716e10b384592a",
    )
    names = []
    if suites & {"train", "chat"}:
        names += dialogue_ids(root, "dev")
    if "train" in suites:
        names += dialogue_ids(root, "train")
    if suites & {"group", "measured"}:
        names += dialogue_ids(root, "group")

    def get(name):
        if not re.fullmatch(r"[a-z0-9-]+", name):
            raise ValueError(name)
        for suffix in [".timeline.json", ".flac"]:
            download(f"{CHORUS}/audio/{name}{suffix}", folder / (name + suffix))
        json.loads((folder / f"{name}.timeline.json").read_text(encoding="utf-8"))

    list(pool.map(get, names))


def natural(root):
    for name, digest in [
        (
            "Whats_something_you_used_RC-514568.wav",
            "b0f106cdb35ce714aa86cadc1836aecd1a05595618df9a977e1324c87a2a36dd",
        ),
        (
            "Whats_something_youve_accidentally_RC-789752.wav",
            "2dd960613ae5acd29431d82d9804b12ac4eef961a3b1a1bde8af7bd2e98b497a",
        ),
        (
            "Whats_the_best_accidental_RC-918844.wav",
            "2556a8484c6ff94cef1c55fef32f7c86079601849d0e8a1145bce17e7859f121",
        ),
        (
            "Whats_the_funniest_thing_RC-550548.wav",
            "b0ab74d88ae6351164a76f6a87b2b31d977ff3c9f1180e95f5751d06743a4dfe",
        ),
    ]:
        download(f"{BOXLY}/{name}", root / "natural" / name, digest)


def vctk(root):
    folder = root / "vctk"
    folder.mkdir(parents=True, exist_ok=True)
    for i, (size, digest) in enumerate(
        [
            (1632317440, "b21515627c730409c8c7728c337274508d626cf927aff50ac99ed859c3015f45"),
            (1631918080, "822b6c11994188c6318c73c34cd2d0a7c555ee16a5658b5347a0d79f3c052ca3"),
            (408862720, "5dc54a143c8a60685f8aa4270efbb22e1c55325a237934b23ce0fe21a689b2f1"),
        ]
    ):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / f"vctk_{i:06}.tar"
            download(f"{VCTK}/shards/{path.name}", path, digest, size)
            with tarfile.open(path) as archive:
                for item in archive:
                    if item.isfile() and re.fullmatch(r"[a-zA-Z0-9]+_[0-9]+_mic2\.flac", item.name):
                        with (
                            archive.extractfile(item) as src,
                            (folder / item.name).open("wb") as dst,
                        ):
                            shutil.copyfileobj(src, dst)


def microsoft(root, suites, pool):
    # Fetch the small LFS pointers, then only download selected mic/render
    # pairs. This also pins their hashes to the upstream commit.
    directories = []
    if suites & {"aec2022", "train", "field"}:
        directories.append("datasets/test_set_icassp2022")
    if "aec2023" in suites:
        directories.append("datasets/blind_test_set_icassp2023")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        base = Path(tmp)

        def git(*args):
            subprocess.run(
                ["git", "-C", base, *args],
                check=True,
                env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
            )

        git("init", "--quiet")
        git("remote", "add", "origin", "https://github.com/microsoft/AEC-Challenge.git")
        git("fetch", "--depth=1", "--filter=blob:limit=1024", "origin", MS_REV)
        git("checkout", MS_REV, "--", *directories)
        download(
            f"https://raw.githubusercontent.com/microsoft/AEC-Challenge/{MS_REV}/{MODEL}",
            root / MODEL,
            "b57bc007046d7230008ad2b802cb378f998ff3d96be074389a4d07533b7d4aaf",
        )
        selected = list(recordings(base, "dev"))
        if suites & {"train", "field"}:
            selected += recordings(base, "train")
        selected += list((base / "datasets/blind_test_set_icassp2023").glob("*/*_mic.wav"))

        pointers = [
            p for mic in selected for p in (mic, mic.with_name(mic.name.replace("_mic.", "_lpb.")))
        ]
        if "field" in suites:
            pointers.extend(local_recordings(base))

        def get(pointer):
            name = pointer.relative_to(base).as_posix()
            _, oid, size = pointer.read_text(encoding="utf-8").splitlines()
            url = f"https://media.githubusercontent.com/media/microsoft/AEC-Challenge/{MS_REV}/"
            download(
                url + quote(name),
                root / name,
                oid.removeprefix("oid sha256:"),
                int(size.split()[1]),
            )

        for i, _ in enumerate(pool.map(get, pointers), 1):
            if i % 100 == 0:
                print(f"{i}/{len(pointers)} files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "suites",
        nargs="+",
        choices=[
            "recognition",
            "field",
            "train",
            "chat",
            "group",
            "measured",
            "brief",
            "natural",
            "rooms",
            "long",
            "long-dev",
            "aec2022",
            "aec2023",
        ],
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    suites = set(args.suites)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        if "recognition" in suites:
            model = (
                f"{HF}/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
                "/resolve/355f4d4884d8afd08aef04b9007a8556d7b463b2"
            )
            download(
                f"{model}/model.int8.onnx",
                args.data / "asr" / "model.int8.onnx",
                "12ca1a2ae7ecf3e0019ef2822307ee0b5cadc9196569e379b4c4026f8205276d",
                237115547,
            )
            download(
                f"{model}/tokens.txt",
                args.data / "asr" / "tokens.txt",
                "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
                315894,
            )
            suites.add("chat")
        if "brief" in suites:
            import brief

            list(
                pool.map(lambda row: brief.prepare(args.data, row, CHORUS, download), brief.clips())
            )
            suites.add("measured")
        if "measured" in suites:
            download(
                "https://ndownloader.figshare.com/files/48711175",
                args.data / "rochester" / "rooms.zip",
                "13e94972bd2c53051049cd49ac6bd77557de2e268770e238222d130a21fb5f63",
                92794867,
            )
        if suites & {"chat", "train", "group", "measured"}:
            chat(args.data, suites, pool)
        if "natural" in suites:
            natural(args.data)
        if suites & {"aec2022", "aec2023", "train", "field"}:
            microsoft(args.data, suites, pool)
        if suites & {"rooms", "train", "long", "long-dev"}:
            vctk(args.data)
