# Replay and train on 48 kHz voice calls

The small Rust regression test runs offline, with the two speakers from this repository's [VoiceBank fixtures](../../tests/fixtures/voicebank). It plays one through a simulated nonlinear speaker and adds a quiet 600 ms reply and a longer local utterance. Loopback arrives in 10, 50 and 60 ms stereo batches. The test checks speaker attenuation and local voice level both before and after the denoiser.

```sh
cargo test --release --locked quiet_reply_during_loud_playback_survives_both_stages -- --nocapture
```

## Listen to a call

Run from the repository root with the usual NoiseTrim build dependencies, Git, curl and FFmpeg with libopus. The commands below use Python 3.12 and a dedicated data directory outside the repository. Only `prepare.py` downloads recordings. See the [source terms](#recordings) before downloading.

```sh
work=../noisetrim-aec
python3 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install -r scripts/aec/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s scripts/aec
python scripts/aec/prepare.py "$work/data" chat
python scripts/aec/benchmark.py "$work/data" chat "$work/demo.csv" --limit 4 --listen "$work/audio"
```

Compare `mic.wav`, `aec.wav` and `out.wav` at the same volume. `playback.wav` is the remote talker, and `local.wav` is the desired voice before the rumble filter. Start at a safe listening level. The microphone can be much louder than the local speaker. Keep levels matched between software versions. Listen for a missing first syllable, clipped short replies, audible repetitions and changes to voice timbre.

`benchmark.py` builds the release-mode Rust library test executable by default. To compare two versions with the same test protocol, save a copy of each executable from `cargo test --release --locked --lib --no-run` and pass `--runner PATH`. Use the same host, models, data, seeds and FFmpeg version. The Rust test feeds the actual packet callback, reference clock, microphone delay, high-pass, AEC, DPDFNet and output gain. It compensates for known pipeline delay. It never searches for the lag that gives the best score.

## Score the small replay pack

If you have the companion `NoiseTrim-replays-48k.zip`, unpack it outside the checkout. The 14 pre-rendered calls cover 22 playback schedules and controls. After installing the Python requirements above, skip the data download and use the pack's launcher from the repository root. Set `run` to the new directory printed by the launcher.

```sh
pack=../NoiseTrim-replays-48k
python "$pack/replay.py" --split development
run="$pack/run-YYYYMMDD-HHMMSS-ffffff"
python scripts/aec/score_replay.py "$pack" "$run" --split development
```

The scorer writes one row per schedule to `scores.csv` in the run directory. Repeating an utterance at several packet sizes tests sensitivity to timing. Count it once when describing the number of different calls. `headphones` and `headphones-silent` have identical microphone audio. Both unchanged flags should be 1 in the `headphones` row. For `far-only`, use the speaker attenuation columns. With the full pipeline, `extra_ms` measures delay beyond the usual 50 ms.

Keep the `final` split separate until model selection is complete. Use the same `--split` for the launcher and scorer. The archive is a small listening and regression sample. Use the full suites for comparisons across talkers, rooms and devices.

## Test the speakers you use for calls

Record **two synchronized tracks** at 48 kHz with the same start time and length. Play a remote voice through your speakers for about ten seconds. Stay silent and record the raw mono microphone as `speaker-mic.wav` and the simultaneous mono or stereo digital loopback as `render.wav`. Disable microphone effects and avoid clipping. Leave the actual acoustic delay intact. Use a separate, isolated mono recording of your reply or the included VoiceBank example.

```sh
python scripts/aec/room_check.py speaker-mic.wav render.wav \
    tests/fixtures/voicebank/clean/p226_004.wav "$work/my-room" \
    --at 3 --ser-db -12 -3 --batch-ms 10 50
```

This offline check keeps your audio on this computer. It creates a new directory. It processes an unchanged speaker-only control and two copies with the reply mixed in at the same instant, at two different levels. The levels compare reply and microphone RMS over the reply interval before high-pass filtering. A common scale prevents clipping. The recorded room sound can include background noise. Mixing in a voice cannot reproduce how a microphone with automatic gain control would have changed its gain during real double-talk.

Open `scores.csv` and compare the time-aligned WAVs within each case at the same listening level. Look for large speaker-only reduction in `aec_far_db`, reply gain near 0 dB in `aec_reply_db`, and the corresponding `out_` values after noise reduction. Check the first and last 120 ms of active speech in the onset and ending columns. Empty cells mean the required speech or playback was absent or too short. The packet sizes are simulated. The delay columns describe signal processing in the replay, excluding driver buffers.

## Run the suites

```sh
python scripts/aec/prepare.py "$work/data" chat rooms group measured brief natural aec2022 aec2023
for suite in chat rooms devices group-dev headphones-dev switches-dev \
             group headphones switches measured brief natural recorded-replies; do
    python scripts/aec/benchmark.py "$work/data" "$suite" "$work/$suite.csv"
done
model="$work/data/AECMOS/AECMOS_local/Run_1668423760_Stage_0.onnx"
for suite in aec2022 aec2023; do
    python scripts/aec/benchmark.py "$work/data" "$suite" "$work/$suite.csv" --aecmos "$model"
done
```

| Suite | Role | What it exercises |
| --- | --- | --- |
| `chat` | Development | 99 short acknowledgements and 56 interruptions from 40 English and Mandarin synthetic dialogues, using the provided turn annotations. Several windows may come from the same dialogue. |
| `rooms` | Development | 144 pairs of distinct voices with a three-second playback lead, target speech-to-echo ratios of −18, −12, −6 and 0 dB, moving paths, distortion, gain changes, drift and transitions to headphones. |
| `devices` | Development | 128 controlled replies over the 64 real loudspeaker recordings in the 2022 development set. Each clip has a matched −12 dB and −3 dB reply from Chorus-Duplex. Playback, echo and background noise remain recorded. |
| `aec2022` | Development | 144 recorded mic/loopback pairs, including motion, double-talk, playback alone and local speech alone. The older NoiseTrim model used this corpus too. |
| `group-dev` | Development | Two remote sources with stereo playback and packet loss. Reuses the 155 development events, with its own seed. Prepare `chat` for this suite. |
| `headphones-dev` | Development | 155 local-only microphone clips. Each is processed twice, with the group playback active and with the same playback stream silent. |
| `switches-dev` | Development | 155 calls with an amplifier mute around the local reply. The loopback still carries the remote voices. |
| `group` | Final check | 136 more replies from 40 separate dialogues. Two independent remote talkers, lost Opus packets, stereo panning and different paths from the two speakers. |
| `headphones` | Final check | The 136 reserved group replies with the playback signal absent from the microphone. Compare the active and silent monitor runs at each stage. |
| `switches` | Final check | The same 136 replies with an external amplifier mute and a return to the same acoustic path. |
| `measured` | Final check | 180 mixtures using 90 measured speaker-to-microphone paths from 14 rooms. Two levels per path, using 90 events from 37 of the same dialogues reserved for group testing. |
| `brief` | Final check | 85 complete sub-second acknowledgments. Each interrupts playback at −12 and −3 dB relative to the speaker echo, for 170 mixtures. |
| `recorded-replies` | Final check | 600 mixtures of annotated local replies and 300 held-out microphone/loopback pairs from the 2023 challenge, each at −12 and −3 dB. Prepare `group` and `aec2023`. |
| `long-dev` | Development | 96 sustained local turns over two remote speakers. The optional ViSQOL audio mode checks the 48 kHz waveforms. |
| `long` | Final check | Same design with four reserved VCTK talkers, disjoint from training and development. |
| `natural` | Final check | 400 non-overlapping eight-second windows of unscripted two-channel conversations from four recordings. Each side takes a turn as the local speaker. Echo is simulated. |
| `aec2023` | Final check | All 800 real recordings, with 300 double-talk, 300 far-end and 200 near-end cases. No enrollment recording or voice identity is used. |

The chat, room and natural simulations use a 48 kHz stereo Opus round trip with 20 ms frames, voice mode at 32, 48 or 64 kb/s, and a mono speaker downmix. This models [Discord's documented voice transport](https://docs.discord.com/developers/topics/voice-connections#voice-data) at the codec boundary. Bit rates, timing, rooms and playback batches are test choices. The group suite needs a shared libopus library (e.g. `libopus0` on Debian). It encodes each participant separately at 48 kHz and decodes each lost 20 ms packet with libopus concealment. Loss is independently sampled at 1%, 3% or 6% per stream plus two consecutive missing packets around the local reply on the main stream. The playback reference and acoustic path both receive the decoded signal. A second participant joins between seconds two and six. This models a group chat without requiring a Discord account. No private Discord recordings or proprietary scores are used.

The measured suite uses the [University of Rochester room impulse responses](https://doi.org/10.60593/ur.d.26801089.v3). It removes the nominal one-second timing offset, retaining 5 ms before the anchor and the entire tail. Each reply interrupts active Opus playback after at least three seconds of adaptation. The two versions use the identical path, packets and playback with the reply at −12 or −3 dB relative to the echo over its annotated duration. Added device delays are 0, 8, 35 or 100 ms. Playback arrives in 10, 20, 30, 50 or 60 ms packets.

The `brief` suite uses the first 85 paths and remote excerpts from `measured`. The [reply manifest](brief.csv) selects 85 additional Chorus-Duplex dialogues, one complete local turn each. The 62 English and 23 Mandarin clips last 216–988 ms, with a median of 604 ms. Fourteen are at most half a second. Exclude turns with another local speaker on the same channel, duplicate dialogue IDs and repeated waveforms. The same words can recur with different voices. The original source offsets are in samples at 48 kHz, with an exclusive end. The checksum covers the left channel as signed 16-bit little-endian PCM. This test reuses playback and rooms across suites. Report its results separately.

The headphone and speaker-switch controls share dialogues with their corresponding group suite. Do not count them as extra independent conversations. Prepare `chat` for the development controls and `group` for the final controls. The switch is applied to both loudspeakers before room convolution, with 10 ms fades. From 2 to 5 seconds the physical output is muted. The room tail decays naturally. The monitor continues to deliver exactly the same samples.

The recorded-replies test is a controlled remix. Each of the 300 recordings contains a real loudspeaker echo and background sound. It receives one of the 136 reserved events from 40 dialogues, chosen in a fixed order. The reply starts three seconds into the clip, over the most energetic eligible half-second. Its level is measured relative to the microphone over the reply interval. Each pair uses the same simulated 10, 30, 50 or 60 ms playback schedule at both levels. Motion labels come from the filenames. There are 284 distinct recording IDs across 300 files. The original, unmodified 2023 calls are scored separately. Treat repeated replies, devices and overlapping suites as related observations.

### Optional full-band listening metric

The short replies are too brief for a long-form quality estimate. The two `long` suites play 10.5 seconds of overlapping English speech. The first 2.5 seconds let the filter adapt. A seven-second local turn fits inside the remaining eight seconds, with a half-second of local silence at each edge. Every ordered pair of local and principal remote speakers appears eight times. A third voice joins between 4 and 8 seconds with separate stereo placement and Opus losses. Levels are −15, −10, −5 and 0 dB relative to the speaker echo over the local turn. Half of the cases include loudspeaker distortion.

```sh
python scripts/aec/prepare.py "$work/data" long-dev
# Python 3.12+, optional
python -m pip install 'jax[cpu]==0.12.2' 'visqol-jax @ git+https://github.com/google/visqol.git@a1598b143e73441b19d7ca054f55cd8f920565bf#subdirectory=jax'
python scripts/aec/long_turns.py "$work/data"
python scripts/aec/benchmark.py "$work/data" long-dev "$work/long-dev.csv" --turn-details --visqol --workers 1
```

[ViSQOL audio mode](https://github.com/google/visqol/tree/a1598b143e73441b19d7ca054f55cd8f920565bf/jax) analyzes 32 auditory bands up to 24 kHz. Disable alignment, realignment and the patch search radius on these time-matched recordings. `*_visqol` is a model estimate (MOS-LQO), and `*_vnsim` is the underlying similarity. The calibration command includes silence because the metric can reward a muted answer over loud echo. It can also score a half-level voice the same as an unchanged one. Interpret these scores alongside speech gain, weak windows, recognition and listening. There are only four local talkers per split. Compare results using the same index and software versions, and avoid population-level inferences from the resampling intervals.

### Stress the headphone case

Use `headphone_stress.py` for several hours of unrelated voices without a speaker-to-microphone path. Prepare VCTK and AEC 2022 for development, plus AEC 2023 for the reserved run. Use the same version of the recording index throughout. The VCTK split is by speaker, after excluding the app’s speech fixtures.

```sh
python scripts/aec/headphone_stress.py "$work/data" "$work/no-path-dev.csv" --split dev
# Run only with frozen parameters.
python scripts/aec/headphone_stress.py "$work/data" "$work/no-path-test.csv" --split test
```

Each split uses 1,024 pairs of distinct speakers, 256 pairs of disjoint sentences from a single speaker, 96 pairs with matching reading prompt indices, 128 local-only device clips paired with unrelated playback and 32 longer, 64-second exchanges. The last two groups reuse speakers or recordings. This is 1,536 calls, about 3.91 hours per split. These counts describe exposures, with repeated speakers and utterances.

The runner disables DPDFNet and checks the AEC output against the high-pass microphone sample by sample. Check both `changed_samples` and `held_samples`. A level or word score can miss even a conspicuous short glitch. Use `--limit 2` for a quick check. Use the separate `headphones` suite above for full-pipeline comparisons against silent playback.

## Check the actual words

The optional recognizer scores complete scripted replies with one local speaker. For the development chat suite, of 155 annotated events, 33 extend beyond the excerpt and 50 more have simultaneous local voices on the same channel. The acoustic tests keep all 155 events. The transcript check uses 39 English and 33 Mandarin replies. The input files, replays and excerpts are 48 kHz. The recognizer does its own internal 16 kHz feature extraction. It never runs in NoiseTrim.

```sh
python -m pip install sherpa-onnx==2.0.4 opencc-python-reimplemented==0.1.7
python scripts/aec/prepare.py "$work/data" recognition
for suite in chat group recorded-replies brief; do
    python scripts/aec/recognition.py "$work/data" "$work/data/asr" "$work/words-$suite.csv" --suite "$suite"
done
```

[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) ([quantized export](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/tree/355f4d4884d8afd08aef04b9007a8556d7b463b2), [model terms](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/3a2c3f2061d13149951b81310803041396fd224f/MODEL_LICENSE.md)) receives the language and a single excerpt padded by 200 ms of silence on each side. It has no transcript, prior conversation or voice-activity filter. Divide the total edit count by the reference length within each language. English uses words with apostrophes removed. Mandarin uses alphanumeric characters after conversion to simplified Chinese. Compare the isolated local track to the mixed microphone, AEC and full output. These estimates include recognition and synthesis errors, especially for very short replies.

To score the listener's end of the call, add `--uplink opus` or `--uplink opus-loss` to the recognizer. These modes need a shared libopus. Each encodes the complete track at 48 kHz with 20 ms frames, duplicated stereo and a 48 kb/s speech setting. This includes the speaker audio preceding each reply. The loss mode drops packets independently with a 2% probability. All systems use identical loss decisions for the same case. Both reply levels for a recording or room also share the same loss trace. The decoder performs packet loss concealment. Both modes drain the encoder and subtract its reported lookahead before extracting the transcript region. Codec latency is external to NoiseTrim.

```sh
python scripts/aec/recognition.py "$work/data" "$work/data/asr" "$work/received.csv" --suite group --uplink opus-loss
```

This tests a simulated voice connection. It omits network queueing, client voice gates, automatic gain control and proprietary processing. Keep these CSVs separate from the direct measurements.

To test a user who answers immediately after joining, keep only the last 300 ms of preceding speaker audio. This retains the exact same microphone samples and words in each scored reply. Compare the direct speech error to an ordinary `recorded-replies` run. Running without the optional uplink isolates the effect of shortening the echo canceller's history.

```sh
python scripts/aec/recognition.py "$work/data" "$work/data/asr" "$work/words-join.csv" --suite recorded-replies --join
```

## Check the first sound of a reply

A good average level can hide a clipped first word. Compare the same reply with two lengths of preceding playback. `--join` starts the app 300 ms before the interruption by cutting exactly 2.7 s from the original three seconds of speaker history. The reply, echo, levels and packet boundaries stay fixed. Use this option with `devices` or `recorded-replies`. Reserve the latter for final evaluation.

```sh
python scripts/aec/benchmark.py "$work/data" devices "$work/warm.csv" --turn-details
python scripts/aec/benchmark.py "$work/data" devices "$work/join.csv" --turn-details --join
```

`--turn-details` also works with `chat`, `group-dev`, `group` and `measured`. Find the first and last 10 ms blocks within 30 dB of the peak local speech power inside the annotation. Measure local voice gain over the first and last 120 ms of that span. Shorter replies use the entire active span. The two windows may overlap. The score starts at the actual event even when the call has just connected. Unlike the 40 ms overlap measures, it includes the first 520 ms of a call. It can include multiple local voices if two people respond together.

`voice_8_16_db` and `voice_16_22_db` measure local speech in two upper-frequency bands, in kHz. Apply identical sixth-order Butterworth bandpass filters to the target, interference and output, then measure projection within the reply. Include a band only when target energy in the band is at least 0.01% of the full reply and RMS reaches −100 dBFS. A 48 kHz file can contain band-limited speech. Report the eligible count for each band.

### Check whether an echo is being mistaken for a reply

A short word can correlate with playback by chance. Run the same speaker recording with the reply, with the sign of the reply reversed, and without the reply. All three replays use the same headroom, noise, reference, packet timing and initial state. Only the local speech changes. Keep the two signal levels separate.

```sh
python scripts/aec/polarity.py "$work/data" "$work/signs.csv" --count 4
python scripts/aec/polarity.py "$work/data" "$work/signs-join.csv" --join
```

Omit `--count` for every development device pair. Use `--held-out` only with a frozen system. Each row describes either the AEC output or the denoised output over the full reply, onset or ending. The edges are identical to the ones used by `--turn-details`.

For outputs `plus` and `minus`, half their difference is the component that changes sign. Half their sum is the component that stays the same. The mean squared error over both trials is **exactly** the error power of the sign-changing component against the clean reply plus the power of the other component.

- `gain_db` measures the projection of the sign-changing component onto the known reply. The ideal is 0 dB. `odd_sdr_db` includes the gain error and other distortion of that component.
- `paired_sdr_db` uses the full mean squared error. Higher is better.
- `even_vs_voice_db` measures the shared component relative to the voice. `change_vs_voice_db` measures how much it differs from the output with no local speech. Lower is better for both.
- `even_reduction_db` and `far_reduction_db` use the recorded speaker-plus-noise energy as the denominator of the residual fraction and report the reduction as a positive number. They are blank when that input is too quiet.

These components diagnose a nonlinear processor. Speech can open a gate that admits echo. Echo suppression can also distort speech. Either effect can contribute to both components. Compare these numbers alongside listening and transcription scores. All ratios are clipped to ±100 dB.

### Would the chat client transmit the reply?

Ask the same three replays to simulate voice activation on the receiving side of the virtual microphone. Both the AEC output and the result after noise reduction pass through each detector. This diagnostic runs offline. It has no effect on NoiseTrim's audio path.

```sh
python -m pip install webrtcvad-wheels==2.0.14.post1
python scripts/aec/polarity.py "$work/data" "$work/signs-gate.csv" --count 4 \
    --activation-output "$work/gates.csv" --webrtc
```

Omit the installation and `--webrtc` for the level tests alone. They use 20 ms frames at 48 kHz, thresholds of −54, −45 and −36 dBFS RMS and a 200 ms release. WebRTC VAD uses mode 2 on mono PCM16 with its own internal timing. These are reproducible voice-chat conditions. Discord's exact detector, automatic gain control and client settings can differ.

The detectors run from the start of the call, including the time before local speech starts. Read the full reply and its onset separately. A remote voice can keep the gate open before anyone replies.

- `clean_pass_pct` is the share of isolated voice energy in frames that would transmit if the microphone heard only the reply.
- `pass_pct` uses that same clean energy with decisions from the two processed mixtures, averaged over signs. An open gate does not guarantee audible speech.
- `open_without_reply_pct` measures the fraction of time the gate opens in the matching interval when only the recorded loudspeaker echo and background are present. Lower is better.
- `ungated_gain_db` and `gated_gain_db` measure the reply projection before and after the gate. If one polarity opens the gate and the other does not, residual echo can contribute to this estimate. Check both the no-reply control and the signed error metrics.

## Compare two runs

```sh
python scripts/aec/compare.py "$work/data" chat "$work/old-chat.csv" "$work/chat.csv" "$work/paired-chat.csv"
python scripts/aec/compare.py "$work/data" chat "$work/old-words-chat.csv" "$work/words-chat.csv" "$work/paired-words-chat.csv" --recognition
```

Match case IDs, scenarios, playback batches and eligible windows before comparing. The output shows each aggregate and its change, with the original subtracted from the new version. For replies it also counts losses exceeding 6 dB and reports median absolute level error. The optional 95% intervals resample paired clusters 2,000 times. Group by primary dialogue for `chat` and the group suites, by measured room for `measured`, by recording ID for device tests and by simulation seed for `rooms`. Secondary voices, speakers and source clips may repeat across groups. These intervals describe variation among the tested examples. They cannot establish performance on the wider population. Below ten clusters, omit intervals. The four natural conversations are also reported individually.

For `devices`, `recorded-replies`, `measured` and `brief`, add `--crossed` to check sensitivity to repeated local voices as well as repeated recordings or rooms. The [pigeonhole bootstrap](https://arxiv.org/abs/0712.1111) resamples the two sets of IDs independently and multiplies their counts for each observed pair. Both reply levels for a pair keep the same weight. Empty draws are repeated. The second count is `other_clusters` and either axis with fewer than ten IDs disables intervals. For `brief` the acoustic comparison uses room and playback dialogue since the short local replies use separate dialogues. In recognition mode the local dialogue is the first axis. Sparse pairings can give conservative intervals. This check still cannot account for shared actors across dialogues.

In recognition mode, the original and new runs must have identical utterance lengths, languages and edit counts on the two source signals. For each language, sum the edits over the entire resampled corpus and divide by its total number of words or characters. An inserted word counts as an error, so rates can exceed 100%. The paired change is in percentage points. Resample by the dialogue that supplies the local voice, including when a reply repeats over several real speaker recordings.

## Interpret the CSVs

Every row is one case. `aec_` is the output directly after echo control. `out_` includes DPDFNet at full attenuation and the output limiter. Report medians for dB values and means for rates and perceptual estimates. A blank cell means insufficient eligible audio. Check the sample counts.

- **Playback alone.** `far_db` measures microphone-to-output energy reduction. In recorded calls this includes any background noise. It is not a measurement of pure echo power. The real suite scores the second half after adaptation and reports the first second separately.
- **Known local voice.** Exclude the first 520 ms while batched loopback settles. In 40 ms windows, mark a source active within 30 dB of its own peak power with a small absolute floor. Require five eligible windows for far-only or overlap scores. `voice_db` measures overlap voice gain. `reply_db` covers the annotated reply itself. Both use a least-squares projection removing the other source first. A level near 0 dB is ideal. `weak_pct` counts overlapping windows retaining less than a quarter of the target amplitude.
- **Unknown artifacts.** `sdr_db` compares the output directly to the high-passed target, including gain error. `overlap_reduction_db` measures reduction of the component projected onto the known interference per window. It does not account for every nonlinear artifact. STOI uses its standard internal speech analysis on eligible full excerpts. Processing and saved audio remain at 48 kHz.
- **Relative echo level.** For each mixture, `compare.py` adds overlap voice gain to the reduction in projected interference, giving `ser_improvement_db`. This estimates the change in speech-to-echo ratio on double-talk. Both gains have a −100 dB floor. A uniform volume cut or complete silence scores zero improvement. Report this alongside reply gain, speech dropouts and distortion.
- **Recorded double-talk.** AECMOS is an optional model estimate, reported separately for echo and other impairment. Use the final third for 2023 and the final half of the duration beyond 15 seconds for 2022, following the [challenge protocol](https://arxiv.org/abs/2309.12553) and [local scorer](https://github.com/microsoft/AEC-Challenge/tree/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac/AECMOS/AECMOS_local). `quiet_pct` counts 20 ms frames with output RMS below one tenth of active microphone RMS. The microphone contains both voices, so this is a mute diagnostic only. A high echo score alone can reward silence.
- **Recorded local-only.** `aec_unchanged` checks sample-for-sample identity with the delayed, high-passed input. DPDFNet is still allowed to remove noise.
- **Headphone control.** `aec_unchanged` compares the active run to the high-passed microphone. `out_unchanged` compares it to the full pipeline with silent playback. Both are sample-for-sample checks. Neither depends on an intelligibility estimator.
- **Speaker switch.** After allowing half a second for propagation and decay, `aec_muted_dry_pct` counts the percentage of 10 ms blocks identical to the microphone between 2.5 and 5 seconds. `*_muted_voice_db` measures voice level over that interval. `*_return_db` measures echo reduction from 5 seconds onward in eligible speaker-only windows. `return_far_ms` is the available duration.
- **Timing.** Each row of the Rust timing trace reports two delays in samples per 10 ms microphone block, before compensation. `hold_ms` is the maximum AEC hold, `delay_ms` the maximum total processing delay and `extra_ms` the maximum increase over the noise reducer's 50 ms delay. `muted_hold_ms` covers the last second of an amplifier mute. Hardware, callback scheduling and codec buffers are excluded. NoiseTrim 1.5 lacks these per-block measurements.
- **How often audio waits.** Of `timed_hops` total blocks, `held_hops` needed AEC buffering and `extra_hops` exceeded the normal 50 ms pipeline delay. A block can count toward the first without counting toward the second. `unheld_pct` is the percentage of blocks requiring no AEC hold. `mean_hold_ms` and `mean_extra_ms` include zero-delay blocks. Pool counts before computing a percentage across calls of different lengths.

To test your own paired files, set `NOISETRIM_AEC_MANIFEST` to a UTF-8 TSV file without a header. Each row contains mono mic WAV, playback WAV, output WAV and playback batch size in 10 ms hops (1–6). Use synchronous 48 kHz PCM16 or float32 WAVs starting at the same time. The shorter file determines the duration. Use a fresh output path. Run `cargo test --release --locked --lib audio::echo_reference::replay::replay_calls -- --ignored --exact`. Output channels are the aligned mic, AEC and full pipeline in that order. Set `NOISETRIM_AEC_TIMING=1` to also write `<output>.timing`, one comma-separated pair of sample counts for each microphone hop. The first is AEC alignment, the second is total processing delay.

Check alignment and speed independently. The first test locates a known impulse in the output with and without the denoiser. The second reports wall-clock time per 10 ms block at four packet sizes. Run it on an idle machine.

```sh
cargo test --release --locked --lib measures_delay_with_timestamped_loopback_batches -- --nocapture
cargo test --release --locked --lib profile_48khz_pipeline -- --ignored --nocapture --test-threads=1
```

## Training a residual echo model

The commands below train a fresh model using the current source. The bundled 249,386-parameter mask was trained on an earlier frozen copy of the streaming feature extractor. The accompanying architecture study includes that exact training source, per-epoch digests, and the shared comparison checkpoints. See the [model card](../../src/dsp/echo/SOURCE.md) for the actual training recipe. The optional second pass below is a way to train a new candidate. Choose a directory on a volume with room for the audio, about 9 GB per feature cache and another 25 MB per training run. Keep downloaded recordings, features and experiments outside the repository. Use a separate directory for each front end and set of training options.

```sh
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python scripts/aec/prepare.py "$work/data" train field
python scripts/aec/extract.py "$work/data" "$work/features" --workers 3
python scripts/aec/train.py "$work/features" "$work/checkpoints" --threads 1
python scripts/aec/checkpoint.py "$work/checkpoints/best.f32"
python scripts/aec/benchmark.py "$work/data" chat "$work/first.csv" --checkpoint "$work/checkpoints/best.f32"
```

The first pass starts from random weights by default. It runs the Rust echo estimator on synchronous 48 kHz samples. The microphone and playback are the only inputs used to fit the room. Powers of the clean voice and interference, and their normalized real cross term, serve as labels. Inactive playback and reference resets mark where to clear the recurrent state. The clean signal follows exactly the same microphone tap and crossfade as the input.

Each epoch contains 5,376 eight-second mixtures, or 11.95 hours of audio. The same source recordings appear under different acoustic conditions. This is the duration of the mixtures. It does not measure unique speech.

| Split | Mixtures per epoch | Contents |
| --- | ---: | --- |
| `train` | 3,072 | Annotated dialogues, real recorded echo mixed with a clean voice, and two independent VCTK talkers in simulated rooms |
| `field` | 1,024 | Native playback levels, far-only examples, VCTK and recorded local speech, including pauses and movement |
| `stereo` | 512 | Two remote sources, independent Opus transport, channel imbalance and different acoustic paths |
| `reply` | 768 | Short local responses mixed over recorded loudspeaker echo, including replies immediately after connection |

An extra 256 examples measure development loss. The training seed controls parameter initialization and shuffle order. Each call has a deterministic seed for its speakers, codec settings, noise, clock drift and room. Defaults are 20 epochs, batches of 16 and AdamW with a cosine learning rate schedule. Over the first seven epochs the loss shifts from an asymmetric speech mask error to a combination of mask, compressed spectrum, signal error, voice projection, echo leakage and local speech activity losses. See [train.py](train.py) for the coefficients.

### Testing feedback from the detector

Use a frozen model to drive adaptation during a second feature extraction. This lets the linear filter learn more slowly while the local user talks. With `--clocked`, the extractor exercises the live playback packet clock and adaptive microphone tap. The offset generates new training mixtures while keeping the development examples fixed. A short fine-tuning run can start from the same checkpoint.

```sh
teacher="$work/checkpoints/best.f32"
python scripts/aec/extract.py "$work/data" "$work/feedback" --clocked --teacher "$teacher" --offset 8192 --workers 3
python scripts/aec/train.py "$work/feedback" "$work/refined" --initial "$teacher" --epochs 4 --warmup 0 --lr 0.00015
python scripts/aec/benchmark.py "$work/data" chat "$work/second.csv" --checkpoint "$work/refined/best.f32"
```

A cache can resume interrupted extraction. Its `cache.json` records the format, sample rate, hop, teacher digest, offset and scheduling choice. Use a new directory when changing the Rust or Python source, recordings or feature layout. Compare development calls and recorded device results together before choosing a model. Reserve the final suites for the selected build.

Checkpoints store input-major little-endian float32 matrices and both GRU bias vectors. The offline Rust test runner can load candidates via `--checkpoint`. Application builds accept the packaged model only. Update the weights, SHA-256 digest and numerical fixture together. The checkpoint command prints the digest and reference values used by the Rust test. Run the entire Rust test suite after updating them.

### Training the output level controller

Freeze the echo model first. The level controller is used only with DPDFNet and an active echo estimate. The network adjusts the level of the denoiser’s surviving spectrum before overlap-add. It cannot substitute raw microphone audio. To reproduce a development run with a candidate echo model, use a fresh directory.

```sh
echo_model="src/dsp/echo/weights.f32"  # or a candidate checkpoint
python scripts/aec/levels.py "$work/data" "$work/levels" "$echo_model" --offset 16384 --scale 2 --workers 2
python scripts/aec/train_levels.py "$work/levels" "$work/controller"
level_model="$work/controller/best.f32"
python scripts/aec/checkpoint.py "$echo_model" --recovery "$level_model"
python scripts/aec/verify.py "$work/data" --checkpoint "$echo_model" --recovery "$level_model"
python scripts/aec/benchmark.py "$work/data" chat "$work/with-levels.csv" --checkpoint "$echo_model" --recovery "$level_model"
```

At scale two there are 2,304 eight-second training examples. They include simulated calls, real recorded echo, stereo conversations, isolated interruptions, background noise and keypresses. Development uses a separate 328 examples. The feature cache includes the echo model digest and the scheduling and mixture settings. Do not mix caches from different source revisions.

Training captures the Rust spectra before and after denoising with the controller disabled. For each 10 ms output block, the two halves of adjacent synthesis windows overlap. A 4 × 4 matrix of dot products between the clean voice, interference and both synthesis terms makes the waveform error and voice projection differentiable without rerunning DPDFNet. Additional products restrict the loss to the annotated reply. These clean signals and event times are training labels only.

The same example appears with zero to four subsequent speech estimates in each batch, limited by the actual committed history. The primary AEC uses no future samples. The controller is downstream of that estimate and can use only audio already available in DPDFNet’s delay. Its gain is smoothed causally and bounded at 4×. The boost is further limited by the level before denoising. Without a trusted speech estimate the gain is exactly one.

`verify.py` compares the Rust output with a separate PyTorch forward pass, a SciPy inverse transform, the actual synthesis window, the startup fade and the output limiter. It checks every sample across five packet schedules. The Rust suite also checks fixed numeric vectors at three context lengths and rejects corrupt parameters. The small controller is embedded directly in both platform builds.

## Recordings

Source revisions are pinned in [prepare.py](prepare.py). The application never downloads these recordings or depends on Python. Keep raw recordings and feature caches outside Git.

- [Chorus-Duplex](https://huggingface.co/datasets/BiggestWave/Chorus-Duplex/tree/098c8e016f3dd36b2dcfdaff9de4d1aac978a462) by David (BiggestWave), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Select multi-question dialogues with interruptions or backchannels by SHA-256 order in each language. First 100 per language for training, next 20 for development and the following 20 for held-out group calls. Use only events beginning during an assistant turn. Cropped, scaled, mixed and processed for echo tests. Background variants credit [VOiCES](https://registry.opendata.aws/lab41-sri-voices/) by SRI International / Lab41, In-Q-Tel, CC BY 4.0.
- [CSTR VCTK v0.92](https://doi.org/10.7488/ds/2645) by Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, University of Edinburgh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via the [humanify mirror](https://huggingface.co/datasets/humanify/vctk/tree/99d29e6b08cccd11306f2d8dbb85433602912308). Use mic 2 from shards 0–2. Exclude fixture speakers and utterances below 25. Sort speakers by hash, use four for development, reserve four and train on 21. Cropped, concatenated and mixed.
- [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge/tree/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac), [terms and citations](https://github.com/microsoft/AEC-Challenge/blob/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac/README.md#dataset-licenses). The training pool uses 201 far-only pairs and 157 local-only recordings from the public 2022 test corpus. The selection excludes the development recording prefixes. A prefix cannot establish that two recordings come from different rooms or hardware models. The public 2023 evaluation corpus is excluded from fitting and selection.
- [University of Rochester room impulse response dataset v3](https://doi.org/10.60593/ur.d.26801089.v3) by Jenna Rutowski, Tre DiPassio, Benjamin R. Thompson, Michael C. Heilemann and Mark F. Bocko, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Shifted and convolved with decoded speech for the measured final check.
- [English Natural Conversation](https://huggingface.co/datasets/BoxlyX/English_Natural_Conversation_ASR_STT/tree/69fb1b784de4ba9144e49403d3235ea3b3e72ebb) by BoxlyX AI Solution, marked MIT by the publisher. Use only for final evaluation.

The dialogue split separates conversation IDs. Synthetic voices and phrases can repeat across IDs. One labeled development reply also occurs in the training audio. None of the 136 labeled group-call replies matched a labeled training or development reply, either directly or after trimming quiet edges, normalizing the peak and rounding to eight bits.

A second check looks at **every utterance** in those conversations. It includes both sides of the call and speech outside the replay windows. Eight group-call utterances matched training audio exactly, two local and six remote. Two more remote utterances matched development audio. The study supplement records these overlaps and repeats comparisons after excluding entire conversations with a matching segment.
