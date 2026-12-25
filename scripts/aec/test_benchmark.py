"""Small regression checks with known answers. No downloads or devices."""

import ctypes.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from benchmark import headphone_metrics, latency, retention, synthetic_metrics
from calls import LENGTH, RATE, Call, device_id, read, recordings
from recognition import edit_distance, single_speaker
from scipy import signal


class Metrics(unittest.TestCase):
    def test_partial_turn_loss_and_high_bands_are_independent(self):
        from benchmark import turn_metrics
        from calls import HOP

        t = np.arange(RATE) / RATE
        near = np.sin(2 * np.pi * 1600 * t) + 0.1 * np.sin(2 * np.pi * 11500 * t)
        near[: 20 * HOP] = 0
        near[80 * HOP :] = 0
        far = 0.7 * np.sin(2 * np.pi * 420 * t)
        aec, out = near.copy(), near.copy()
        aec[: 32 * HOP] *= 0.1
        out[68 * HOP :] *= 0.5
        stages = np.column_stack((near + far, aec, out))
        metrics = turn_metrics((2 * HOP, RATE), near, far, stages)
        self.assertAlmostEqual(metrics["aec_onset_db"], -20)
        self.assertAlmostEqual(metrics["out_onset_db"], 0)
        self.assertAlmostEqual(metrics["aec_ending_db"], 0)
        self.assertAlmostEqual(metrics["out_ending_db"], -6.0206, places=4)
        self.assertEqual(metrics["edge_ms"], 120)
        self.assertIn("out_voice_8_16_db", metrics)
        self.assertNotIn("out_voice_16_22_db", metrics)
        self.assertEqual(turn_metrics((0, HOP), near, far, stages), {})
        self.assertEqual(turn_metrics((24 * HOP, 31 * HOP), near, far, stages)["edge_ms"], 70)

    def test_upper_voice_band_requires_actual_local_content(self):
        from benchmark import turn_metrics

        t = np.arange(RATE) / RATE
        near = np.sin(2 * np.pi * 19200 * t)
        far = np.sin(2 * np.pi * 600 * t)
        stages = np.column_stack((near + far, near + far, 0.6 * near))
        metrics = turn_metrics((RATE // 4, RATE), near, far, stages)
        self.assertAlmostEqual(metrics["aec_voice_16_22_db"], 0, places=6)
        self.assertAlmostEqual(metrics["out_voice_16_22_db"], 20 * np.log10(0.6))
        self.assertNotIn("aec_voice_8_16_db", metrics)

    def test_mid_call_join_preserves_packet_phase_and_the_whole_reply(self):
        from benchmark import joined_call
        from calls import HOP

        signal = np.arange(LENGTH)
        event = 3 * RATE, 7 * RATE
        for batch in (1, 3, 5, 6):
            call = Call(signal, 2 * signal, 3 * signal, "test", batch, event)
            part = joined_call(call)
            self.assertEqual(part.event[0], RATE * 3 // 10)
            self.assertEqual((len(signal) - len(part.target)) % (batch * HOP), 0)
            for name in ("target", "mic", "playback"):
                np.testing.assert_array_equal(
                    getattr(call, name)[slice(*event)], getattr(part, name)[slice(*part.event)]
                )

    def test_microphone_hold_can_fit_in_the_existing_denoiser_delay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(latency(folder), {})
            path = folder / "stages.wav.timing"
            path.write_text("0,2400\n1920,2400\n1920,2400\n0,2400\n")
            self.assertEqual(
                latency(folder),
                {
                    "timed_hops": 4,
                    "held_hops": 2,
                    "extra_hops": 0,
                    "mean_hold_ms": 20,
                    "mean_extra_ms": 0,
                    "hold_ms": 40,
                    "unheld_pct": 50,
                    "delay_ms": 50,
                    "extra_ms": 0,
                    "hold_changes": 2,
                },
            )
            path.write_text("2448,2448\n")
            self.assertEqual(latency(folder)["extra_ms"], 1)

    def test_short_holds_preserve_single_sample_precision_in_latency_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "stages.wav.timing"
            path.write_text("0,2400\n1,2400\n2400,2400\n2401,2401\n")
            result = latency(folder)
            self.assertEqual(result["held_hops"], 3)
            self.assertEqual(result["extra_hops"], 1)
            self.assertAlmostEqual(result["mean_extra_ms"], 1 / (4 * 48))
            self.assertAlmostEqual(result["extra_ms"], 1 / 48)
            for record in ("1,2,3", "-1,2400", "2448,2400"):
                path.write_text(record)
                with self.assertRaises(ValueError):
                    latency(folder)

    def test_headphones_require_identical_audio_in_both_stages(self):
        silent = np.array([[0.5, 0.5, 0.1], [0.2, 0.2, 0.0]])
        active = silent.copy()
        for stage, expected in [(None, (1, 1)), (1, (0, 1)), (2, (1, 0))]:
            active[:] = silent
            if stage:
                active[1, stage] += 1e-8
            self.assertEqual(tuple(headphone_metrics(active, silent).values()), expected)
        active[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "microphone"):
            headphone_metrics(active, silent)

    def test_edit_counts_include_additions_and_missing_words(self):
        self.assertEqual(edit_distance(["I", "hear", "you"], ["I", "see"]), 2)
        self.assertEqual(edit_distance("你好", "你好啊"), 1)
        self.assertEqual(edit_distance("你好", ""), 2)

    def test_only_one_local_transcript_per_scored_reply(self):
        reply = {"speaker": "user_1", "start_sec": 1, "end_sec": 2}
        remote = dict(reply, speaker="assistant")
        before = {"speaker": "user_2", "start_sec": 0.1, "end_sec": 1}
        self.assertTrue(single_speaker(reply, [before, reply, remote]))
        other = dict(before, end_sec=1 + 1 / RATE)
        self.assertFalse(single_speaker(reply, [other, reply, remote]))

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        voice, echo = rng.normal(0, 0.04, (2, LENGTH))
        voice[: RATE * 2] = 0
        cls.call = Call(voice + echo, echo, voice, "interruption", 3, (RATE * 2, RATE * 3))
        cls.speech, cls.echo = signal.sosfilt(
            signal.butter(2, 80, "high", fs=RATE, output="sos"), [voice, echo]
        )
        cls.mic = cls.speech + cls.echo

    def score(self, y):
        return synthetic_metrics(self.call, np.column_stack((self.mic, y, y)))

    def test_speaker_mute_preserves_loopback_and_scores_the_return_separately(self):
        from group import speaker_switch

        playback = np.column_stack([self.call.playback] * 2)
        echo = speaker_switch(playback)[:, 0]
        self.assertTrue(np.all(echo[2 * RATE : 5 * RATE] == 0))
        np.testing.assert_array_equal(playback[:, 0], self.call.playback)
        np.testing.assert_array_equal(echo[6 * RATE :], playback[6 * RATE :, 0])
        target = self.call.target.copy()
        target[5 * RATE :] = 0
        call = Call(target + echo, playback, target, "reply", 5)
        mic, voice, remote = signal.sosfilt(
            signal.butter(2, 80, "high", fs=RATE, output="sos"),
            [call.mic, target, echo],
        )
        aec = mic.copy()
        aec[5 * RATE :] = 0.1 * mic[5 * RATE :]
        output = 0.5 * voice + 0.01 * remote
        scores = synthetic_metrics(call, np.column_stack([mic, aec, output]), switch=True)
        self.assertEqual(scores["aec_muted_dry_pct"], 100)
        self.assertAlmostEqual(scores["aec_muted_voice_db"], 0)
        self.assertAlmostEqual(scores["out_muted_voice_db"], 20 * np.log10(0.5))
        self.assertAlmostEqual(scores["aec_return_db"], 20, places=4)
        self.assertAlmostEqual(scores["out_return_db"], 40, places=4)

    def test_gain_and_leakage_are_separate(self):
        for gain, echo in [(0.5, 0.2), (1.0, 1.0)]:
            scores = self.score(gain * self.speech + echo * self.echo)
            for k in ("aec_voice_db", "out_reply_db"):
                self.assertAlmostEqual(scores[k], 20 * np.log10(gain), places=5)
            for k in ("out_overlap_reduction_db", "aec_far_db"):
                self.assertAlmostEqual(scores[k], -20 * np.log10(echo), places=5)

    def test_ser_improvement_is_invariant_to_common_gain(self):
        from compare import measures

        for gain in (0.1, 0.5, 1.0):
            scores = self.score(gain * (self.speech + 0.25 * self.echo))
            row = {k: str(v) for k, v in scores.items()}
            self.assertAlmostEqual(measures(row)["out_ser_improvement_db"], 20 * np.log10(4))
        silence = {k: str(v) for k, v in self.score(np.zeros_like(self.mic)).items()}
        self.assertEqual(measures(silence)["aec_ser_improvement_db"], 0)

    def test_echo_alone_and_silence_get_no_speech_credit(self):
        for fake in (self.echo, np.zeros_like(self.mic)):
            scores = self.score(fake)
            self.assertLess(scores["out_reply_db"], -90)
            self.assertLessEqual(scores["aec_sdr_db"], 0.0)
            self.assertEqual(scores["out_weak_pct"], 100.0)
        stats = retention(np.column_stack((self.mic, self.mic, np.zeros_like(self.mic))))
        self.assertEqual(stats, {"aec_quiet_pct": 0.0, "out_quiet_pct": 100.0})

    def test_wrong_timeline_fails(self):
        with self.assertRaisesRegex(ValueError, "timelines"):
            synthetic_metrics(
                self.call,
                np.column_stack((np.roll(self.mic, 480), self.speech, self.speech)),
            )


class Fixtures(unittest.TestCase):
    @unittest.skipUnless(ctypes.util.find_library("opus"), "shared libopus unavailable")
    def test_loss_exercises_the_decoder_and_preserves_timing(self):
        from group import receive

        x = np.random.default_rng(42).standard_normal(RATE).astype("f") * 0.05
        loss = np.zeros(50, dtype=bool)
        full = receive(x, 48, loss)
        loss[25:27] = True
        missing = receive(x, 48, loss)
        self.assertEqual(full.shape, x.shape)
        self.assertEqual(missing.shape, full.shape)
        self.assertTrue(np.isfinite(missing).all())
        np.testing.assert_array_equal(missing[: RATE // 2], full[: RATE // 2])
        self.assertGreater(np.max(abs(missing[RATE // 2 :] - full[RATE // 2 :])), 0.001)
        self.assertGreater(np.max(abs(missing[RATE // 2 : RATE // 2 + 1920])), 0.001)

    @unittest.skipUnless(ctypes.util.find_library("opus"), "shared libopus unavailable")
    def test_long_turns_use_independent_speakers_and_keep_the_scorer_at_48k(self):
        import long_turns as lt

        talkers = []

        def speech(person, n, rng):
            talkers.append(person)
            return rng.standard_normal(n).astype("f") * 0.05

        with (
            patch("long_turns.speakers", return_value=list(range(4))),
            patch("long_turns.voice", side_effect=speech),
        ):
            call = lt.long_call(Path("test"), 37, "dev")
            with self.assertRaises(ValueError):
                lt.long_call(Path("test"), 37, "train")
        self.assertEqual(len(set(talkers)), 3)
        self.assertEqual(call.playback.shape, (lt.LENGTH, 2))
        self.assertFalse(np.array_equal(*call.playback.T))
        start, end = call.event
        self.assertEqual(end - start, 7 * RATE)
        self.assertFalse(call.target[:start].any())
        self.assertFalse(call.target[end:].any())
        self.assertGreater(np.max(abs(call.target[start:end])), 0.01)
        self.assertLessEqual(np.max(abs(call.mic)), 0.951)
        stages = np.stack((call.mic, call.target, call.target * 0.5), axis=-1)
        with patch("long_turns.estimator") as model:
            model.return_value.return_value = (4.0, 0.92)
            values = lt.quality(call, stages)
            self.assertEqual(values["out_vnsim"], 0.92)
            self.assertEqual(model.return_value.call_count, 3)
            for i, invocation in enumerate(model.return_value.call_args_list):
                reference, out = invocation.args
                self.assertEqual(reference.shape, (8 * RATE,))
                np.testing.assert_array_equal(out, stages[-8 * RATE :, i])

    def test_no_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mic.wav"
            sf.write(path, np.zeros(480), 44100)
            with self.assertRaisesRegex(ValueError, "48 kHz"):
                read(path)

    def test_recorded_reply_pairs_keep_the_same_path_and_transcript(self):
        from benchmark import cases
        from calls import device_chat
        from compare import groups
        from recognition import labelled_turns

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recordings = root / "datasets" / "blind_test_set_icassp2023" / "farend-singletalk"
            recordings.mkdir(parents=True)
            source = root / "turn.wav"
            turn = {"start_sec": 0.25, "end_sec": 0.75, "text": "OK"}
            rng = np.random.default_rng(9071)
            speech = rng.normal(0, 0.03, (RATE, 2)).astype("f")
            sf.write(source, speech, RATE, subtype="FLOAT")
            path = "moving_farend-singletalk-with-movement_"
            echo = rng.normal(0, 0.04, LENGTH).astype("f")
            sf.write(recordings / (path + "mic.wav"), echo, RATE, subtype="FLOAT")
            sf.write(recordings / (path + "lpb.wav"), echo * 2, RATE, subtype="FLOAT")
            with patch("calls.conversations", return_value=[(source, turn)]) as dialogues:
                self.assertEqual(cases(root, "recorded-replies"), [0, 1])
                dialogues.assert_called_once_with(root, "group")
                self.assertEqual(
                    list(labelled_turns(root, "recorded-replies")),
                    [(0, source, turn), (1, source, turn)],
                )
                calls = [device_chat(root, i, final=True) for i in range(2)]
                self.assertEqual(calls[0].batch, calls[1].batch)
                for i, call in enumerate(calls):
                    self.assertEqual(call.event, (3 * RATE, 3 * RATE + RATE // 2))
                    np.testing.assert_array_equal(call.playback, echo * 2)
                    np.testing.assert_allclose(call.mic - call.target, echo, atol=1e-7)
                    event = slice(*call.event)
                    ratio = np.linalg.norm(call.target[event]) / np.linalg.norm(echo[event])
                    self.assertAlmostEqual(20 * np.log10(ratio), [-12, -3][i], places=4)
                    cluster, tags = groups(root, "recorded-replies", str(i), call.kind)
                    crossed, _ = groups(root, "recorded-replies", str(i), call.kind, True)
                    self.assertEqual(crossed, (cluster, source.stem))
                    self.assertEqual(cluster, "moving")
                    self.assertIn("moving", tags)

    def test_device_ids_are_disjoint_across_recording_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "datasets" / "test_set_icassp2022" / "farend-singletalk"
            folder.mkdir(parents=True)
            for i in range(90):
                (folder / f"ID_{i}_farend-singletalk_mic.wav").touch()
                (folder / f"ID_{i}_farend-singletalk-with-movement_mic.wav").touch()
            train = {device_id(p) for p in recordings(root, "train")}
            dev = {device_id(p) for p in recordings(root, "dev")}
            self.assertTrue(train and dev)
            self.assertTrue(train.isdisjoint(dev))


class Comparison(unittest.TestCase):
    def test_paired_resampling(self):
        from compare import paired_stats

        # Different numbers of utterances per source. A constant change
        # must be reproduced even when a whole dialogue is omitted.
        pairs = [(i, i * 1.5, i * 1.5 + 3) for i in range(12) for _ in range(i % 3 + 1)]
        stats = paired_stats(pairs, np.median, 200, np.random.default_rng(2))
        self.assertEqual(stats["clusters"], 12)
        self.assertEqual(stats["n"], 24)
        self.assertEqual((stats["low"], stats["high"]), (3, 3))

    def test_paired_rows_require_the_same_scenarios(self):
        from compare import pairs

        with self.assertRaisesRegex(ValueError, "Unmatched"):
            list(pairs({"3": {}}, {"4": {}}))
        with self.assertRaisesRegex(ValueError, "scenario"):
            list(pairs({"3": {"scenario": "room"}}, {"3": {"scenario": "drift"}}))

    def test_bootstrap_matches_duplicate_and_concatenate(self):
        from compare import paired_stats

        # Unequal cluster sizes, even and odd draws, repeated values,
        # more than one batch and different rank orders in the two runs.
        rng = np.random.default_rng(42)
        ids = np.repeat(np.arange(19), rng.integers(1, 7, 19))
        rng.shuffle(ids)
        a = rng.integers(0, 20, len(ids))
        b = rng.normal(size=len(ids))
        lengths = rng.integers(1, 10, len(ids))
        rows = list(zip(ids, a, b))
        draws = np.random.default_rng(10).integers(19, size=(532, 19))
        samples = [np.concatenate([np.flatnonzero(ids == j) for j in draw]) for draw in draws]
        for reducer, units in ((np.mean, None), (np.median, None), (np.mean, lengths)):
            stats = paired_stats(rows, reducer, len(draws), np.random.default_rng(10), units)
            if units is None:
                delta = [reducer(b[i]) - reducer(a[i]) for i in samples]
            else:
                delta = [(b[i].sum() - a[i].sum()) / lengths[i].sum() for i in samples]
            np.testing.assert_allclose(
                [stats["low"], stats["high"]],
                np.quantile(delta, (0.025, 0.975)),
                atol=1e-12,
            )

    def test_crossed_resampling_repeats_intersections_on_both_axes(self):
        from compare import cluster_weights, paired_stats

        # Two levels on the same pair must always have equal multiplicity.
        dialogue = np.repeat(np.arange(13), 4)
        device = np.repeat(np.arange(26) % 11, 2)
        change = np.sin(np.arange(len(dialogue)))
        pairs = [((a, b), 0.0, x) for a, b, x in zip(dialogue, device, change)]
        stats = paired_stats(pairs, np.median, 200, np.random.default_rng(77))
        self.assertEqual((stats["clusters"], stats["other_clusters"]), (13, 11))
        rng = np.random.default_rng(77)
        sources = rng.integers(13, size=(200, 13))
        devices = rng.integers(11, size=(200, 11))
        delta = []
        for selected, active in zip(sources, devices):
            copies = np.bincount(selected, minlength=13)[dialogue]
            copies *= np.bincount(active, minlength=11)[device]
            delta.append(np.median(np.repeat(change, copies)))
        np.testing.assert_allclose(
            [stats["low"], stats["high"]], np.quantile(delta, (0.025, 0.975))
        )
        # Many empty draws for a diagonal of two cells. Return the requested
        # number of usable draws and omit intervals for small source pools.
        axis = np.unique([1, 2], return_inverse=True)
        weights = np.vstack(list(cluster_weights([axis, axis], 400, rng)))
        self.assertEqual(weights.shape, (400, 2))
        self.assertTrue(np.all(weights.sum(axis=1)))
        few = [((i, i % 4), 0, 1) for i in range(12)]
        self.assertNotIn("low", paired_stats(few, np.mean, 200, rng))

    def test_recognition_uses_corpus_denominators_and_paired_transcripts(self):
        from compare import compare_recognition

        def record(language, units, mic, local, aec, out):
            return {
                "scenario": "chat",
                "language": language,
                "units": units,
                "mic": mic,
                "local": local,
                "aec": aec,
                "out": out,
            }

        before = {
            "0": record("en", "2", "2", "0", "1", "2"),
            "1": record("en", "8", "4", "1", "2", "0"),
            "2": record("zh", "4", "3", "0", "1", "2"),
        }
        after = {**before, "0": {**before["0"], "out": "1"}}
        sources = [(0, Path("x"), {}), (1, Path("x"), {}), (2, Path("y"), {})]
        with patch("recognition.labelled_turns", return_value=sources):

            def results():
                return {
                    row["metric"]: row
                    for row in compare_recognition(None, "recorded-replies", before, after, 20)
                }

            expected = results()
            self.assertEqual(expected["out_wer_pct"]["before"], 20)
            self.assertEqual(expected["out_wer_pct"]["delta"], -10)
            self.assertEqual(expected["out_wer_pct"]["clusters"], 1)
            self.assertEqual(expected["out_cer_pct"]["before"], 50)
            after["0"]["local"] = "1"
            with self.assertRaisesRegex(ValueError, "Mismatched local"):
                results()


if __name__ == "__main__":
    unittest.main()
