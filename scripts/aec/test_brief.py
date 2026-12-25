"""Complete sub-second replies, from source offsets through paired room mixes."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brief
import numpy as np
import soundfile as sf
from benchmark import cases
from calls import LENGTH, RATE
from measured import measured_call
from recognition import labelled_turns


class BriefReplies(unittest.TestCase):
    def test_manifest_has_one_complete_reply_per_conversation(self):
        rows = brief.clips()
        self.assertEqual(len({r["dialogue_id"] for r in rows}), 85)
        self.assertEqual(len({r["pcm16_sha256"] for r in rows}), len(rows))
        self.assertEqual(len(rows), 85)
        self.assertEqual(len(cases(None, "brief")), 170)
        for row in rows:
            self.assertRegex(row["dialogue_id"], r"^[a-z0-9_-]+$")
            self.assertTrue(row["text"].strip())
            self.assertTrue(0 < int(row["end_sample"]) - int(row["start_sample"]) <= RATE)

    def test_channel_extraction_and_paired_levels(self):
        rng = np.random.default_rng(451)
        local = rng.integers(-16000, 16000, RATE // 4, dtype=np.int16)
        row = {
            "dialogue_id": "turn-en-001",
            "start_sample": "1234",
            "end_sample": str(1234 + len(local)),
            "text": "Thanks.",
            "pcm16_sha256": hashlib.sha256(local.astype("<i2").tobytes()).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as tmp, patch("brief.clips", return_value=(row,)):
            root = Path(tmp)
            source = root / "far.flac"
            stereo = rng.integers(-4000, 4000, size=(LENGTH, 2), dtype=np.int16)
            sf.write(source, stereo, RATE)

            def get(url, dest):
                self.assertEqual(url, "source/audio/turn-en-001.flac")
                stereo[1234 : 1234 + len(local), 0] = local
                sf.write(dest, stereo, RATE)

            brief.prepare(root, row, "source", get)
            np.testing.assert_array_equal(brief.samples(root, row), local / 32768.0)
            labels = list(labelled_turns(root, "brief"))
            self.assertEqual([x[0] for x in labels], [0, 1])
            self.assertEqual(labels[0][2], labels[1][2])
            self.assertEqual(labels[0][2]["end_sec"], 0.25)
            event = (source, {"start_sec": 3, "end_sec": 5})
            with (
                patch("measured.responses", return_value=["room/ir.wav"]),
                patch("measured.impulse", return_value=np.array([1.0])),
                patch("measured.events", return_value=[event]),
                patch("measured.opus", side_effect=lambda x, kbps: x),
            ):
                a, b = [measured_call(root, i, brief=True) for i in range(2)]
            self.assertEqual(a.event, b.event)
            self.assertEqual(a.event[1] - a.event[0], len(local))
            np.testing.assert_array_equal(a.playback, b.playback)
            for call, db in [(a, -12), (b, -3)]:
                window = slice(*call.event)
                echo = (call.mic - call.target)[window]
                ratio = np.linalg.norm(call.target[window]) / np.linalg.norm(echo)
                self.assertAlmostEqual(20 * np.log10(ratio), db, places=4)
            local[0] ^= 1
            with self.assertRaisesRegex(ValueError, "Wrong reply"):
                brief.check(row, local)


if __name__ == "__main__":
    unittest.main()
