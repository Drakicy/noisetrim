# Echo cancellation at 48 kHz

Select the playback device that actually drives the speakers. Enable **Echo cancellation** in **On** mode, then record the NoiseTrim output in another application. **Test** plays the microphone locally and bypasses echo cancellation. NoiseTrim excludes its own output device from the reference.

- **Waiting for playback** means the device opened and NoiseTrim is waiting for enough loopback audio. A silent device can also send valid packets containing zeros.
- **Speaker unavailable** means the reference could not be opened or is still connecting. NoiseTrim keeps the microphone running at the same processing delay. The reference worker retries independently.
- With **System default**, changing the playback device starts a new echo path. NoiseTrim keeps audio flowing and crossfades to the new timing if it changes.

## Check the live delay

While a call is running and the playback device is sending audio, hover over **Speaker device**. The tooltip shows how much extra audio NoiseTrim buffers for echo cancellation on the latest block. A value of **0 ms** means the echo control fits in the current processing schedule. You can still have delay from noise reduction, the audio devices and the call itself. The tooltip reports the active path even if the worker has kept an older reference available for the next burst of playback.

## Where the delay goes

At 48 kHz, NoiseTrim processes 480 microphone samples at a time. With on-time playback, echo cancellation (AEC) uses the **current 10 ms block**. It adds **zero samples of buffering**. That does not make the entire microphone path instantaneous. The input block still has to arrive, processing takes CPU time and the operating system, devices and calling app have buffers of their own.

| Processing | Added AEC delay with on-time playback | Total signal-processing delay |
| --- | ---: | ---: |
| Rumble filter and output gain | 0 ms | 0 ms |
| AEC alone | 0 ms | 0 ms |
| DPDFNet alone | 0 ms | 50 ms |
| AEC and DPDFNet | 0 ms | 50 ms |

Sometimes the reference packet arrives **after** the microphone has already picked up the speaker. Only a confirmed path can trigger a microphone hold. Acoustic travel time and playback buffering may already cover the gap. If a hold is needed, DPDFNet can use up to 2,400 samples of its own delay. With a hold of `H` samples, the total is `H` with noise reduction off and `max(2400, H)` with it on. The safety cap is 3,120 samples (65 ms), so the additional delay with DPDFNet is at most 15 ms. The worker never waits for a new packet.

For example, consider a nearby speaker with 1 ms of acoustic delay. In a timestamped replay with loopback delivered every 50 ms, the first block in each batch is 40 ms late. Once the echo is confirmed, the AEC-only tap uses 40 ms of microphone history. The full pipeline still produces output after 50 ms. With a 60 ms acoustic path the same packets require no microphone hold. The [impulse tests](../src/audio/echo_reference/timing.rs) measure the peak at the actual output sample.

Packet timing also matters. The following measurements use the same 1 ms echo path. The microphone supplies a 480-sample block every 10 ms. The batch offset is the amount by which a complete packet misses its nominal deadline.

| Loopback packet | Batch offset | AEC alone | AEC + DPDFNet | Extra delay over DPDFNet alone |
| --- | ---: | ---: | ---: | ---: |
| 128 samples (2.67 ms) | 0 samples | 2 ms | 50 ms | 0 ms |
| 480 samples (10 ms) | 0 samples | 0 ms | 50 ms | 0 ms |
| 2,880 samples (60 ms) | 0 samples | 50 ms | 50 ms | 0 ms |
| 2,880 samples (60 ms) | 23 samples | 60 ms | 60 ms | 10 ms |

With 128-sample packets, 480 samples of capture do not line up with a whole number of playback packets. The missing tail cycles through 96, 64, 32 and 0 samples. With a 60 ms packet, a small change of phase can put the entire packet on the other side of a microphone deadline. Both cases explain why the tooltip uses the measured microphone delay instead of estimating it from packet size.

A late reference also costs CPU time. The denoiser advances its recurrent state only when the corresponding microphone block has its echo correction. It uses already captured audio to compute provisional context. It reuses matching predictions and discards predictions after a changed input. With the verified DPDFNet-2 graph, the current mask and filter taps can reconstruct up to two spectra early. For a corrected microphone block, this reuses the latest available mask on future low-frequency context taps. Uncorrected speech and unrecognized model layouts use ordinary inference.

## What protects a brief reply

1. **Keep the clocks separate.** Timestamp the first sample in each packet on a common monotonic clock. At 48 kHz, read the playback block at capture time. A small reserve for clock drift lives on the playback side. Fill missing samples with silence and discard late duplicates. After two seconds of complete on-time playback, release an obsolete packet delay.
2. **Verify the echo path.** Search up to one second of past playback by phase-weighted cross-correlation. Check the waveform around each peak and require consistent evidence before moving the reference. This history adds no capture delay. The first fraction of a call may still contain echo while the filter learns the path.
3. **Predict the room echo.** For stereo, keep the half-sum and half-difference of left and right on the same clock. This preserves even opposite-polarity playback. Each active channel has a partitioned frequency-domain Kalman filter covering 160 ms of reflections. Adapt a second filter in the background. Promote it only when its residual improves on both the microphone and the current estimate. The local speech detector slows adaptation during overlapping speech.
4. **Suppress residual playback.** The [speech and echo model](../src/dsp/echo/SOURCE.md) uses the reference, the predicted echo and the remaining microphone signal. Its 48 gains interpolate across frequency. The current block occupies the flat part of the analysis window. The edges use 8 ms of history and a 2 ms reflection of the current block. A short crossfade applies the old and new corrections to the same samples. There is no wait for the next microphone block.
5. **Keep the voice on its original timeline.** Feed the corrected microphone into DPDFNet at the original sample positions. Keep speech estimates synchronized with those samples. A late correction cannot move a previously emitted word. The final output level and peak protection add no extra buffering.

## Limits

Large clock discontinuities, clipping, rapid motion and long reflections can leave audible echo. If the matching render samples arrive after the output deadline they cannot fix audio already sent. Mono playback uses one path. More than two channels are averaged. Output with DPDFNet can still differ from the original voice, even when echo cancellation is inactive. Headphone controls compare against the **same denoiser** with silent playback.

See the [research notes](aec-research.md) and [training and evaluation instructions](../scripts/aec/README.md) for the study design, recording sources and metric definitions.

## Regression checks

Run `cargo test --release --locked` for timestamp, sample-rate, clock drift, packet gap, delay, headphone transition, quiet double-talk, high-frequency, model and pipeline tests. The Linux tests marked as needing an isolated PulseAudio server must only be run with a dedicated test server and speech fixture.

For a hardware check, use a recording of normal speech over the speakers, start speaking softly while it is playing, then pause playback and resume. Repeat with the default output switched between the speakers and headphones. Check that the quiet voice remains intelligible, the level stays stable during a switch, and the output meter tooltip reports no growing dropout count. Test the actual speaker and microphone pair on each target system.
