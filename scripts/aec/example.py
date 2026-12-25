"""Reproduce the README speaker echo example with the bundled VoiceBank recordings."""

from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
from benchmark import replay, test_binary
from calls import RATE, read


def main():
    clean = Path("tests/fixtures/voicebank/clean")
    speaker = clean / "p226_008.wav"
    far = read(speaker)
    reply = read(clean / "p257_009.wav")

    # One direct speaker path and two reflections. The local voice joins mid-sentence.
    mic = far * 0
    for ms, gain in [(36, 0.6), (67, 0.21), (94, -0.1)]:
        delay = ms * RATE // 1000
        mic[delay:] += gain * far[:-delay]
    mic[3 * RATE : 3 * RATE + len(reply)] += 0.5 * reply

    dest = Path("target/audio-examples")
    dest.mkdir(parents=True, exist_ok=True)
    before = dest / "echo-before.wav"
    sf.write(before, mic, RATE, subtype="PCM_16")
    with TemporaryDirectory() as tmp:
        stages = replay(test_binary(), Path(tmp), before, speaker, 1)
    sf.write(dest / "echo-after.wav", stages[:, 2], RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
