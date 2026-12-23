# Echo cancellation at 48 kHz

Select the playback device that actually drives the speakers. Enable **Echo cancellation** in **On** mode, then record the NoiseTrim output in another application. **Test** plays the microphone locally and bypasses echo cancellation. NoiseTrim excludes its own output device from the reference.

- **Waiting for playback** means the device opened and NoiseTrim is waiting for enough loopback audio. A silent device can also send valid packets containing zeros.
- **Speaker unavailable** means the reference could not be opened or is still connecting. NoiseTrim keeps the microphone running at the same processing delay. The reference worker retries independently.
- With **System default**, changing the playback device starts a new echo path. NoiseTrim keeps audio flowing and crossfades to the new timing if it changes.

## Processing

The worker processes mono blocks of 480 samples. It applies the optional rumble filter, echo cancellation, DPDFNet, then the output adjustment and peak protection. Echo cancellation normally adds 25 ms for alignment and 2 ms for synthesis. Enabling DPDFNet adds another 50 ms. These figures exclude audio device and host buffers.

Some drivers deliver playback in batches too late for normal alignment. When late packets repeatedly overlap a gap, NoiseTrim measures how much audio was missing and increases the buffer for that stream. It moves the microphone and speaker timelines together, crossfading over one block. The extra delay is bounded at 39 ms. In timestamped tests, batches arriving every 10, 20 or 30 ms needed no extra delay. Batches arriving every 40, 50 or 60 ms needed about 10, 20 or 30 ms respectively. Reopening loopback starts a fresh measurement.

1. Timestamp the first sample in each packet from its reported age on a common monotonic clock. Use packet length when a usable device timestamp is unavailable. Follow sample counts through short callback bursts. If the measured position stays more than 32 ms ahead of the counted samples for 60 ms, re-anchor the stream. Discard discontinuous audio before resampling.
2. Select playback samples for the **capture timestamp**. A slow rate correction follows independent device clocks. Fill missing samples with silence and discard late copies. Keep the learned room response when a brief interruption ends in phase. Reset it on a long gap or a change of timing. The audio worker never waits for the reference.
3. Locate the acoustic path by phase-weighted cross-correlation. Search up to one second of past audio using overlapping windows. Confirm a change before moving the reference. This history adds no microphone delay.
4. Predict the linear echo with a partitioned frequency-domain Kalman filter covering 160 ms of reflections. Adapt a second filter in the background. Promote it only when its residual improves on both the microphone and the current estimate.
5. Apply the [causal speech and echo model](../src/dsp/echo/SOURCE.md) to the residual. Interpolate the 48 band gains and synthesize only the correction. The speech estimate eases suppression during double-talk. With very little evidence of local speech, the mask suppresses residual playback more strongly, including energy above 8 kHz. A missing or uncorrelated reference still allows local audio through.

## Limits

A single downmix cannot represent independent stereo paths or channels that cancel each other. Clipping, strong nonlinear playback, rapid device movement and long room tails can leave echo. If the matching render samples arrive after the microphone deadline, they cannot fix audio already sent. In this case preserving local speech takes priority. The denoiser may still change speech after echo cancellation.

## Regression checks

Run `cargo test --release --locked` for timestamp, sample-rate, clock drift, packet gap, delay, headphone transition, quiet double-talk, high-frequency, model and pipeline tests. The Linux tests marked as needing an isolated PulseAudio server must only be run with a dedicated test server and speech fixture.

For a hardware check, use a recording of normal speech over the speakers, start speaking softly while it is playing, then pause playback and resume. Repeat with the default output switched between the speakers and headphones. Check that the quiet voice remains intelligible, the level stays stable during a switch, and the output meter tooltip reports no growing dropout count. Test the actual speaker and microphone pair on each target system.
