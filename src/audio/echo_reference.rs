use std::time::Duration;

use rubato::{Resampler, SincFixedOut};

#[cfg(any(target_os = "windows", target_os = "linux"))]
use cpal::HostId;

use super::*;
use crate::{
    dsp::{
        Delay, EchoFrame, blend,
        echo::{AEC_DELAY, EchoCancellation},
    },
    resample::sinc_parameters,
};

/// Keeps the microphone history needed to switch echo cancellation during capture.
#[derive(Default)]
pub(super) struct EchoReference {
    current: Option<ReferenceStream>,
    processor: Option<ReferenceProcessor>,
    next_check: Option<Instant>,
    enabled: bool,
    delay_mix: Option<f32>,
}

impl EchoReference {
    pub(super) fn update(
        &mut self,
        enabled: bool,
        selected_speaker: Option<&str>,
        output: Option<&str>,
        now: Instant,
    ) {
        self.enabled = enabled;
        if !enabled {
            // Finish the fade on the next microphone block before closing loopback.
            self.next_check = None;
            return;
        }
        let processor = self.processor.get_or_insert_with(ReferenceProcessor::new);
        if self.next_check.is_some_and(|check| now < check) {
            return;
        }
        self.next_check = Some(now + Duration::from_secs(1));
        let speaker = match selected_speaker {
            Some(id) => device(id, false).ok(),
            None => cpal::default_host().default_output_device(),
        };
        let usable = speaker.and_then(|speaker| {
            let id = speaker.id().ok()?;
            (supports(&id)
                && selectable(&id, false)
                && !output.is_some_and(|out| id.to_string() == out))
            .then_some((speaker, id))
        });
        let Some((speaker, id)) = usable else {
            self.current = None;
            return;
        };
        if self
            .current
            .as_ref()
            .is_some_and(|stream| stream.speaker == id)
        {
            return;
        }
        self.current = None;
        let result = ReferenceStream::open(speaker, id).and_then(|stream| {
            processor.attach()?;
            Ok(stream)
        });
        self.current = result.ok();
    }

    pub(super) fn capture_discontinuity(&mut self) -> Result<()> {
        if let Some(reference) = &mut self.current {
            let queued = reference.input.slots();
            reference.input.read_chunk(queued)?.commit_all();
            reference.clock.pause()?;
        }
        Ok(())
    }

    pub(super) fn ready(&self) -> bool {
        self.enabled && self.current.is_some()
    }

    pub(super) fn process(&mut self, mic: &Frame) -> Option<EchoFrame> {
        let processor = self.processor.get_or_insert_with(ReferenceProcessor::new);
        let target_mix = f32::from(self.enabled);
        let delay_mix = self.delay_mix.get_or_insert(target_mix);
        if self
            .current
            .as_ref()
            .is_some_and(|reference| reference.errors.try_recv().is_ok())
        {
            self.current = None;
        }
        let reference = match self.current.as_mut().map(ReferenceStream::read).transpose() {
            Ok(reference) => reference.flatten(),
            Err(error) => {
                eprintln!("Echo reference paused: {error:#}");
                self.current = None;
                None
            }
        };
        let mut frame = processor.process(mic, reference);
        if !self.enabled {
            processor.echo = None;
        }
        if processor.echo.is_none() {
            self.current = None;
        }
        if self.enabled || *delay_mix > 0.0 {
            let mut input_mix = *delay_mix;
            blend(mic, &mut frame.input, &mut input_mix, target_mix);
            blend(mic, &mut frame.output, delay_mix, target_mix);
            Some(frame)
        } else {
            None
        }
    }
}

struct ReferenceStream {
    _stream: Stream,
    speaker: DeviceId,
    input: Consumer<f32>,
    errors: Receiver<()>,
    clock: ReferenceClock,
    primed: bool,
}

impl ReferenceStream {
    fn open(speaker: Device, id: DeviceId) -> Result<Self> {
        let (monitor, supported) = reference_device(speaker, &id)?;
        let rate = supported.sample_rate() as usize;
        ensure!(
            rate >= 8_000 && supported.channels() > 0,
            "Unsupported speaker reference format"
        );
        let clock = ReferenceClock::new(rate)?;
        let (producer, input) = RingBuffer::new(rate / 4);
        let (send_error, errors) = mpsc::sync_channel(1);
        let config = stream_config(&monitor, &supported);
        let stream = pcm_format!(
            supported.sample_format(),
            reference_capture,
            &monitor,
            config,
            producer,
            send_error
        )?;
        Ok(Self {
            _stream: stream,
            speaker: id,
            input,
            errors,
            clock,
            primed: false,
        })
    }

    fn read(&mut self) -> Result<Option<(Frame, bool)>> {
        let mut render = [0.0; HOP];
        let reconnected = self.clock.read(&mut self.input, &mut render)?;
        // A newly attached stream has no usable reference until its queue
        // is primed. Once primed, gaps still carry the previous echo tail.
        self.primed |= self.clock.running;
        Ok(self.primed.then_some((render, reconnected)))
    }
}

// Hold the mic behind the reference queue and sinc filter so even a short
// acoustic echo remains causal across normal callback jitter.
const ALIGNMENT_SAMPLES: usize = RATE * 25 / 1000;

struct ReferenceProcessor {
    echo: Option<EchoCancellation>,
    microphone: Delay,
    dry: Delay,
    echo_mix: f32,
    disconnected_hops: usize,
    warming_up: bool,
}

impl ReferenceProcessor {
    fn new() -> Self {
        Self {
            echo: None,
            microphone: Delay::new(ALIGNMENT_SAMPLES),
            dry: Delay::new(AEC_DELAY),
            echo_mix: 0.0,
            disconnected_hops: 0,
            warming_up: false,
        }
    }

    fn attach(&mut self) -> Result<()> {
        if self.echo.is_none() {
            self.echo = Some(EchoCancellation::new()?);
            self.echo_mix = 0.0;
            self.disconnected_hops = 0;
            // Prime the native microphone FIFO before selecting its output.
            self.warming_up = true;
        }
        Ok(())
    }

    fn process(&mut self, mic: &Frame, reference: Option<(Frame, bool)>) -> EchoFrame {
        let delayed = self.microphone.push(*mic);
        let dry = self.dry.push(delayed);
        let Some(echo) = &mut self.echo else {
            return EchoFrame {
                input: dry,
                output: dry,
            };
        };

        // Preserve the echo tail during callback gaps. After detach, give
        // earlier playback a short tail before fading to the aligned mic.
        let connected = reference.is_some();
        let (render, reacquired) = reference.unwrap_or(([0.0; HOP], false));
        self.disconnected_hops = if connected {
            0
        } else {
            self.disconnected_hops.saturating_add(1)
        };
        let apply_aec =
            !std::mem::take(&mut self.warming_up) && (connected || self.disconnected_hops <= 3);
        let processed = if reacquired {
            echo.reset_reference()
                .and_then(|()| echo.process(&render, &delayed))
        } else {
            echo.process(&render, &delayed)
        };
        let output = match processed {
            Ok(mut cleaned) => {
                blend(&dry, &mut cleaned, &mut self.echo_mix, f32::from(apply_aec));
                cleaned
            }
            Err(error) => {
                eprintln!("Echo cancellation paused: {error:#}");
                self.echo = None;
                self.echo_mix = 0.0;
                dry
            }
        };
        EchoFrame { input: dry, output }
    }
}

struct ReferenceClock {
    converter: SincFixedOut<f32>,
    scratch: Vec<f32>,
    rate: usize,
    target: usize,
    max_queue: usize,
    running: bool,
    reacquire: bool,
    error: f64,
    integral: f64,
}

impl ReferenceClock {
    fn new(rate: usize) -> Result<Self> {
        let converter =
            SincFixedOut::new(RATE as f64 / rate as f64, 1.01, sinc_parameters(), HOP, 1)?;
        let scratch = vec![0.0; converter.input_frames_max()];
        Ok(Self {
            converter,
            scratch,
            rate,
            target: rate * 13 / 1000,
            max_queue: rate * 60 / 1000,
            running: false,
            reacquire: true,
            error: 0.0,
            integral: 0.0,
        })
    }

    fn pause(&mut self) -> Result<()> {
        self.converter.reset();
        self.running = false;
        self.reacquire = true;
        self.error = 0.0;
        // A missing callback changes alignment, but the reopened stream
        // still reads the same oscillator until the device changes.
        self.converter
            .set_resample_ratio_relative(1.0 - self.integral, false)?;
        Ok(())
    }

    // Returns true on the first frame after a discontinuity. While waiting
    // for a new reference, the caller's zero frame advances the AEC normally.
    fn read(&mut self, input: &mut Consumer<f32>, render: &mut Frame) -> Result<bool> {
        let available = input.slots();
        if self.running && available > self.max_queue {
            self.pause()?;
        }
        let count = self.converter.input_frames_next();
        if self.running && available < count {
            input.read_chunk(available)?.commit_all();
            self.pause()?;
            return Ok(false);
        }
        if !self.running {
            let start = count + self.target;
            if available < start {
                return Ok(false);
            }
            // Start with a known amount of history even if the device
            // delivered a large packet or the worker was stalled.
            input.read_chunk(available - start)?.commit_all();
            self.running = true;
        }
        let queued = input.slots() - count;
        let samples = &mut self.scratch[..count];
        input.pop_entire_slice(samples)?;
        self.converter
            .process_into_buffer(&[&*samples], std::slice::from_mut(render), None)?;

        // Track the long-term queue trend. Filtering across callbacks avoids
        // steering the ratio directly from the latest packet's arrival time.
        let error = (queued as f64 - self.target as f64) / self.rate as f64;
        self.error += 0.01 * (error - self.error);
        self.integral = (self.integral + 0.00018 * self.error).clamp(-0.002, 0.002);
        let trim = (0.25 * self.error + self.integral).clamp(-0.002, 0.002);
        self.converter
            .set_resample_ratio_relative(1.0 - trim, true)?;
        Ok(std::mem::take(&mut self.reacquire))
    }
}

pub(super) fn supports(id: &DeviceId) -> bool {
    #[cfg(target_os = "windows")]
    return id.host() == HostId::Wasapi;
    #[cfg(target_os = "linux")]
    return id.host() == HostId::PulseAudio;
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = id;
        false
    }
}

#[cfg(target_os = "windows")]
fn reference_device(speaker: Device, id: &DeviceId) -> Result<(Device, SupportedStreamConfig)> {
    ensure!(
        id.host() == HostId::Wasapi,
        "Echo cancellation requires a WASAPI playback device"
    );
    // CPAL enables WASAPI loopback when opening a render endpoint for capture.
    let config = speaker.default_output_config()?;
    Ok((speaker, config))
}

#[cfg(target_os = "linux")]
fn reference_device(_: Device, id: &DeviceId) -> Result<(Device, SupportedStreamConfig)> {
    ensure!(
        id.host() == HostId::PulseAudio,
        "Echo cancellation requires a PulseAudio-compatible speaker monitor"
    );
    let monitor = find_device(&virtual_mic::monitor_source(id)?)?;
    let config = monitor.default_input_config()?;
    Ok((monitor, config))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn reference_device(_: Device, _: &DeviceId) -> Result<(Device, SupportedStreamConfig)> {
    anyhow::bail!("Echo cancellation has no speaker reference on this system")
}

fn reference_capture<T>(
    device: &Device,
    config: StreamConfig,
    output: Producer<f32>,
    errors: SyncSender<()>,
) -> Result<Stream>
where
    T: SizedSample + 'static,
    f32: FromSample<T>,
{
    let mut capture = reference_audio(output, config.channels as usize);
    let stream = device.build_input_stream(
        config,
        move |samples: &[T], _| capture(samples),
        move |error| {
            if !matches!(
                error.kind(),
                ErrorKind::Xrun | ErrorKind::RealtimeDenied | ErrorKind::DeviceChanged
            ) {
                let _ = errors.try_send(());
            }
        },
        Some(Duration::from_secs(2)),
    )?;
    stream.play()?;
    Ok(stream)
}

fn reference_audio<T>(mut output: Producer<f32>, channels: usize) -> impl FnMut(&[T]) + Send
where
    T: SizedSample,
    f32: FromSample<T>,
{
    // LocalVQE uses one reference channel. Downmix before buffering and resampling.
    move |samples| {
        let frames = samples.chunks_exact(channels);
        let count = output.slots().min(frames.len());
        if let Ok(mut chunk) = output.write_chunk(count) {
            let (head, tail) = chunk.as_mut_slices();
            for (destination, samples) in head.iter_mut().chain(tail).zip(frames) {
                *destination = samples
                    .iter()
                    .map(|sample| {
                        let sample = sample.to_sample::<f32>();
                        if sample.is_finite() {
                            sample.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .sum::<f32>()
                    / channels as f32;
            }
            chunk.commit_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech_fixture() -> Result<Vec<f32>> {
        let wav = hound::WavReader::new(std::io::Cursor::new(include_bytes!(
            "../../tests/fixtures/voicebank/clean/p236_028.wav"
        )))?;
        Ok(wav
            .into_samples::<i16>()
            .take(RATE)
            .map(|sample| sample.map(|sample| sample as f32 / 32768.0))
            .collect::<std::result::Result<_, _>>()?)
    }

    #[test]
    fn downmix_clamps_input_and_handles_nonfinite_samples() -> Result<()> {
        let (output, mut input) = RingBuffer::new(4);
        let mut capture = reference_audio(output, 2);
        capture(&[2.0_f32, -0.5, f32::NAN, -2.0, 0.75, f32::INFINITY]);
        let mut mixed = [0.0; 3];
        input.pop_entire_slice(&mut mixed)?;
        assert_eq!(mixed, [0.25, -0.5, 0.375]);
        Ok(())
    }

    #[test]
    fn echo_switch_controls_delay_even_without_a_reference() {
        let now = Instant::now();
        let mut echo = EchoReference {
            next_check: Some(now + Duration::from_secs(1)),
            ..EchoReference::default()
        };
        echo.update(true, None, None, now);
        let mut output = Vec::new();
        for hop in 0..5 {
            let frame = std::array::from_fn(|i| if hop == 1 && i == 31 { 0.3 } else { 0.0 });
            output.extend(echo.process(&frame).expect("AEC enabled").output);
        }
        let nonzero: Vec<_> = output
            .iter()
            .enumerate()
            .filter(|(_, s)| **s != 0.0)
            .collect();
        assert_eq!(nonzero, [(HOP + 31 + ALIGNMENT_SAMPLES + AEC_DELAY, &0.3)]);
        echo.update(false, None, None, now);
        let leaving = echo.process(&[0.2; HOP]).expect("AEC fade");
        assert!(leaving.output[0] < leaving.output[HOP - 1]);
        assert_eq!(leaving.output[HOP - 1], 0.2);
        assert_eq!(leaving.input, leaving.output);
        assert!(echo.process(&[0.2; HOP]).is_none());
    }

    #[test]
    fn missing_reference_matches_the_expected_dpdfnet_timeline() -> Result<()> {
        let speech = speech_fixture()?;
        for enabled in [false, true] {
            let params = Params {
                echo_cancel: enabled,
                ..Params::default()
            };
            let now = Instant::now();
            let mut echo = EchoReference {
                next_check: Some(now + Duration::from_secs(1)),
                ..EchoReference::default()
            };
            echo.update(enabled, None, None, now);
            let mut actual = Pipeline::new(params)?;
            let mut dry = Pipeline::new(params)?;
            let mut alignment = Delay::new(ALIGNMENT_SAMPLES + AEC_DELAY);
            for frame in speech.as_chunks::<HOP>().0 {
                let (processed, _) =
                    actual.process_frame(frame, params, false, |input| echo.process(input))?;
                let (expected, _) = dry.process_frame(frame, params, false, |input| {
                    enabled.then(|| {
                        let delayed = alignment.push(*input);
                        EchoFrame {
                            input: delayed,
                            output: delayed,
                        }
                    })
                })?;
                assert_eq!(processed, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn live_aec_switch_crossfades_speech_with_and_without_dpdfnet() -> Result<()> {
        let speech = speech_fixture()?;
        let now = Instant::now();
        let in_hop = 55;
        let out_hop = 75;
        for denoise in [false, true] {
            let mut params = Params {
                denoise,
                high_pass: false,
                ..Params::default()
            };
            let mut echo = EchoReference::default();
            let mut actual = Pipeline::new(params)?;
            let mut expected = Pipeline::new(params)?;
            for (hop, frame) in speech.as_chunks::<HOP>().0.iter().enumerate() {
                params.echo_cancel = (in_hop..out_hop).contains(&hop);
                // Simulate capture without a speaker endpoint.
                echo.next_check = Some(now + Duration::from_secs(1));
                echo.update(params.echo_cancel, None, None, now);
                let (processed, levels) =
                    actual.process_frame(frame, params, true, |input| echo.process(input))?;

                let expected_input = std::array::from_fn(|i| {
                    let current = frame[i];
                    let delayed = (hop * HOP + i)
                        .checked_sub(ALIGNMENT_SAMPLES + AEC_DELAY)
                        .map_or(0.0, |sample| speech[sample]);
                    let fade = (i + 1) as f32 * (1.0 / HOP as f32);
                    match hop {
                        hop if hop == in_hop => current + fade * (delayed - current),
                        hop if hop == out_hop => current + (1.0 - fade) * (delayed - current),
                        _ if params.echo_cancel => delayed,
                        _ => current,
                    }
                });
                let (crossfaded, _) = expected.process(&expected_input, params)?;
                assert_eq!(processed, crossfaded, "DPDFNet {denoise}, block {hop}");
                assert_eq!(
                    levels.stages[0],
                    [crate::dsp::rms(&expected_input); 2],
                    "AEC graph with DPDFNet {denoise}, block {hop}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn measures_processing_delay_for_all_effect_switch_settings() -> Result<()> {
        let impulse_at = 25 * HOP + 173;
        // Sample counts at 48 kHz, with the native AEC receiving a silent reference.
        for (denoise, echo_cancel, expected) in [
            (false, false, 0),
            (false, true, 1_296),
            (true, false, 2_400),
            (true, true, 3_696),
        ] {
            let params = Params {
                denoise,
                echo_cancel,
                high_pass: false,
                // Keep a measurable impulse even when DPDFNet treats it as noise.
                attenuation: 6,
                ..Params::default()
            };
            let mut pipeline = Pipeline::new(params)?;
            let mut echo = echo_cancel.then(ReferenceProcessor::new);
            if let Some(echo) = &mut echo {
                echo.attach()?;
            }
            let mut output = Vec::new();
            for hop in 0..40 {
                let raw = std::array::from_fn(|i| {
                    if hop * HOP + i == impulse_at {
                        0.25
                    } else {
                        0.0
                    }
                });
                let (frame, levels) = pipeline.process_frame(&raw, params, true, |input| {
                    echo.as_mut()
                        .map(|echo| echo.process(input, Some(([0.0; HOP], false))))
                })?;
                let [input_db, output_db] = levels.stages[0];
                assert_eq!(input_db, output_db, "Silent AEC graph, block {hop}");
                output.extend(frame);
            }
            assert!(output.iter().all(|sample| sample.is_finite()));
            let (peak, amplitude) = output
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap();
            assert!(amplitude.abs() > 0.001);
            let delay = peak - impulse_at;
            eprintln!("DPDFNet {denoise}, AEC {echo_cancel}: {delay} samples");
            assert_eq!(delay, expected);
        }
        Ok(())
    }

    #[test]
    fn full_strength_dpdfnet_keeps_speech_on_the_expected_timeline() -> Result<()> {
        let speech = speech_fixture()?;
        for (echo_cancel, expected) in [(false, 2_400), (true, 3_696)] {
            let params = Params {
                echo_cancel,
                high_pass: false,
                ..Params::default()
            };
            let mut pipeline = Pipeline::new(params)?;
            let mut echo = echo_cancel.then(ReferenceProcessor::new);
            if let Some(echo) = &mut echo {
                echo.attach()?;
            }
            let mut output = Vec::new();
            for hop in 0..(speech.len() + 4_000).div_ceil(HOP) {
                let raw =
                    std::array::from_fn(|i| speech.get(hop * HOP + i).copied().unwrap_or_default());
                let (frame, _) = pipeline.process_frame(&raw, params, false, |input| {
                    echo.as_mut()
                        .map(|echo| echo.process(input, Some(([0.0; HOP], false))))
                })?;
                output.extend(frame);
            }
            let delay = (0..=4_000)
                .max_by(|&a, &b| {
                    let correlation = |offset| {
                        speech
                            .iter()
                            .zip(&output[offset..])
                            .step_by(8)
                            .map(|(input, output)| input * output)
                            .sum::<f32>()
                    };
                    correlation(a).total_cmp(&correlation(b))
                })
                .unwrap();
            eprintln!("Full-strength DPDFNet, AEC {echo_cancel}: {delay} samples");
            assert!(
                delay.abs_diff(expected) <= 1,
                "Measured {delay}, expected {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn attaching_and_detaching_keeps_the_microphone_timeline() -> Result<()> {
        let mut processor = ReferenceProcessor::new();
        let mut output = Vec::new();
        for hop in 0..12 {
            if hop == 2 {
                processor.attach()?;
            }
            let frame = std::array::from_fn(|i| {
                if i == 31 {
                    0.03 * (hop + 1) as f32
                } else {
                    0.0
                }
            });
            let reference = (2..7).contains(&hop).then_some(([0.0; HOP], hop == 2));
            let frame = processor.process(&frame, reference);
            assert_eq!(frame.input, frame.output);
            output.extend(frame.output);
        }
        let mut impulse = 0;
        for (i, sample) in output.iter().enumerate().filter(|&(_, &s)| s != 0.0) {
            assert_eq!(i, impulse * HOP + 31 + ALIGNMENT_SAMPLES + AEC_DELAY);
            assert_eq!(*sample, 0.03 * (impulse + 1) as f32);
            impulse += 1;
        }
        assert_eq!(impulse, 10);
        Ok(())
    }

    #[test]
    fn downmix_before_resampling_matches_resampling_both_channels() -> Result<()> {
        for rate in [44_100, 96_000] {
            let chunk = rate / 100;
            let (output, mut mixed_input) = RingBuffer::new(4 * chunk);
            let (mut left_output, mut left_input) = RingBuffer::new(4 * chunk);
            let (mut right_output, mut right_input) = RingBuffer::new(4 * chunk);
            let mut capture = reference_audio(output, 2);
            let mut mono = ReferenceClock::new(rate)?;
            let mut left = ReferenceClock::new(rate)?;
            let mut right = ReferenceClock::new(rate)?;
            let mut resets = 0;
            for hop in 0..24 {
                // Three missing 10 ms packets force a reference restart.
                if !(8..11).contains(&hop) {
                    let samples = |frequency: f32, gain: f32| -> Vec<f32> {
                        (0..chunk)
                            .map(|i| {
                                let t = (hop * chunk + i) as f32 / rate as f32;
                                (std::f32::consts::TAU * frequency * t).sin() * gain
                            })
                            .collect()
                    };
                    let a = samples(317.0, 0.7);
                    let b = samples(2_093.0, 0.3);
                    capture(
                        &a.iter()
                            .zip(&b)
                            .flat_map(|(&a, &b)| [a, b])
                            .collect::<Vec<_>>(),
                    );
                    left_output.push_entire_slice(&a)?;
                    right_output.push_entire_slice(&b)?;
                }
                let (mut mixed, mut a, mut b) = ([0.0; HOP], [0.0; HOP], [0.0; HOP]);
                let reset = mono.read(&mut mixed_input, &mut mixed)?;
                resets += usize::from(reset);
                assert_eq!(reset, left.read(&mut left_input, &mut a)?);
                assert_eq!(reset, right.read(&mut right_input, &mut b)?);
                for i in 0..HOP {
                    assert!((mixed[i] - (a[i] + b[i]) * 0.5).abs() < 1e-6);
                }
            }
            assert_eq!(resets, 2);
        }
        Ok(())
    }
}
