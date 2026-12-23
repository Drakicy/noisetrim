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
    monitor: Option<Monitor>,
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
            self.monitor = None;
            return;
        }
        if self.monitor.is_none() {
            if self.next_check.is_some_and(|check| now < check) {
                return;
            }
            self.next_check = Some(now + Duration::from_secs(1));
            match Monitor::start(selected_speaker, output) {
                Ok(monitor) => self.monitor = Some(monitor),
                Err(err) => eprintln!("Cannot watch the playback device: {err:#}"),
            }
        }
        let Some(monitor) = &self.monitor else {
            return;
        };
        match monitor.changes.try_recv() {
            Ok(Some((stream, echo))) => {
                self.processor
                    .get_or_insert_with(ReferenceProcessor::new)
                    .connect(echo);
                self.current = Some(stream);
            }
            Ok(None) => self.current = None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.monitor = None;
                self.current = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }

    pub(super) fn capture_discontinuity(&mut self) -> Result<()> {
        if let Some(reference) = &mut self.current {
            // The ring may already contain the matching render samples for
            // the new capture block. Re-prime by timestamp on the next read.
            reference.clock.pause()?;
            reference.primed = false;
        }
        if let Some(processor) = &mut self.processor {
            processor.microphone.clear();
            processor.dry.clear();
            processor.echo_mix = 0.;
            processor.warming_up = true;
            if let Some(echo) = &mut processor.echo {
                echo.reset_reference();
            }
        }
        Ok(())
    }

    pub(super) fn status(&self) -> EchoStatus {
        match &self.current {
            Some(s) if self.enabled && s.clock.running => EchoStatus::Receiving,
            Some(_) if self.enabled => EchoStatus::Waiting,
            _ => EchoStatus::Unavailable,
        }
    }

    #[cfg(test)]
    fn process(&mut self, mic: &Frame) -> Option<EchoFrame> {
        self.process_at(mic, Instant::now())
    }

    pub(super) fn process_at(&mut self, mic: &Frame, at: Instant) -> Option<EchoFrame> {
        let processor = self.processor.get_or_insert_with(ReferenceProcessor::new);
        let target_mix = f32::from(self.enabled);
        let delay_mix = self.delay_mix.get_or_insert(target_mix);
        if self
            .current
            .as_ref()
            .is_some_and(|reference| reference.errors.try_recv().is_ok())
        {
            self.current = None;
            self.monitor = None;
        }
        let reference = match self.current.as_mut().map(|s| s.read(at)).transpose() {
            Ok(reference) => reference.flatten(),
            Err(error) => {
                eprintln!("Echo reference paused: {error:#}");
                self.current = None;
                self.monitor = None;
                None
            }
        };
        let mut frame = processor.process(mic, reference);
        if !self.enabled {
            processor.echo = None;
            processor.alignment = ALIGNMENT_SAMPLES;
        }
        if processor.echo.is_none() && self.current.is_some() {
            self.current = None;
            self.monitor = None;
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

type Prepared = (ReferenceStream, Box<EchoCancellation>);

/// The helper owns CPAL and any OS-specific stream handles for their entire
/// lifetime. The audio worker only polls a bounded mailbox and the sample ring.
/// Dropping the mailbox wakes the helper, including a blocked send on a switch.
struct Monitor {
    _stop: SyncSender<()>,
    changes: Receiver<Option<Prepared>>,
}

impl Monitor {
    fn start(selected: Option<&str>, output: Option<&str>) -> Result<Self> {
        let selected = selected.map(str::to_owned);
        let output = output.map(str::to_owned);
        let (stop, shutdown) = mpsc::sync_channel(1);
        let (send, changes) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("noisetrim-loopback".into())
            .spawn(move || {
                let mut active: Option<(DeviceId, Stream)> = None;
                let mut failed = false;
                loop {
                    let target = match selected.as_deref() {
                        Some(id) => device(id, false).ok(),
                        None => cpal::default_host().default_output_device(),
                    }
                    .and_then(|speaker| {
                        let id = speaker.id().ok()?;
                        (supports(&id)
                            && selectable(&id, false)
                            && !output.as_ref().is_some_and(|out| id.to_string() == *out))
                        .then_some((speaker, id))
                    });
                    if active.as_ref().map(|x| &x.0) != target.as_ref().map(|x| &x.1) {
                        if active.take().is_some() && send.send(None).is_err() {
                            break;
                        }
                        if let Some((speaker, id)) = target {
                            match ReferenceStream::open(speaker, &id) {
                                Ok((stream, prepared)) => {
                                    if send.send(Some(prepared)).is_err() {
                                        break;
                                    }
                                    active = Some((id, stream));
                                    failed = false;
                                }
                                Err(err) => {
                                    if !failed {
                                        eprintln!("Cannot start speaker reference: {err:#}");
                                    }
                                    failed = true;
                                }
                            }
                        }
                    }
                    if !matches!(
                        shutdown.recv_timeout(Duration::from_secs(1)),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    ) {
                        break;
                    }
                }
            })?;
        Ok(Self {
            _stop: stop,
            changes,
        })
    }
}

struct ReferenceStream {
    input: Consumer<stamp::Sample>,
    errors: Receiver<()>,
    clock: ReferenceClock,
    primed: bool,
}

struct Render {
    samples: Frame,
    reset: bool,
    alignment: usize,
}

impl ReferenceStream {
    fn open(speaker: Device, id: &DeviceId) -> Result<(Stream, Prepared)> {
        let (monitor, supported) = reference_device(speaker, id)?;
        let rate = supported.sample_rate() as usize;
        ensure!(
            rate >= 8_000 && supported.channels() > 0,
            "Unsupported speaker reference format"
        );
        let echo = Box::new(EchoCancellation::new()?);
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
        Ok((
            stream,
            (
                Self {
                    input,
                    errors,
                    clock,
                    primed: false,
                },
                echo,
            ),
        ))
    }

    fn read(&mut self, at: Instant) -> Result<Option<Render>> {
        let mut render = [0.0; HOP];
        let reset = self.clock.read(&mut self.input, &mut render, at)?;
        // A newly attached stream has no usable reference until its queue
        // is primed. Once primed, gaps still carry the previous echo tail.
        self.primed |= self.clock.running;
        Ok(self.primed.then(|| self.clock.block(render, reset)))
    }
}

// Hold the mic behind the reference queue and sinc filter so even a short
// acoustic echo remains causal across normal callback jitter.
const ALIGNMENT_SAMPLES: usize = RATE * 25 / 1000;
const MAX_ALIGNMENT: usize = ALIGNMENT_SAMPLES + 4 * HOP;

struct ReferenceProcessor {
    echo: Option<Box<EchoCancellation>>,
    microphone: Delay,
    alignment: usize,
    dry: Delay,
    echo_mix: f32,
    disconnected_hops: usize,
    warming_up: bool,
}

impl ReferenceProcessor {
    fn new() -> Self {
        Self {
            echo: None,
            microphone: Delay::new(MAX_ALIGNMENT),
            alignment: ALIGNMENT_SAMPLES,
            dry: Delay::new(AEC_DELAY),
            echo_mix: 0.0,
            disconnected_hops: 0,
            warming_up: false,
        }
    }

    #[cfg(test)]
    fn attach(&mut self) -> Result<()> {
        self.connect(Box::new(EchoCancellation::new()?));
        Ok(())
    }

    fn connect(&mut self, echo: Box<EchoCancellation>) {
        self.echo = Some(echo);
        self.echo_mix = 0.;
        self.disconnected_hops = 0;
        // Fill the short synthesis delay before selecting the new output.
        self.warming_up = true;
    }

    fn process(&mut self, mic: &Frame, reference: Option<Render>) -> EchoFrame {
        let alignment = reference.as_ref().map_or(self.alignment, |r| r.alignment);
        let mut delayed = self.microphone.tap(alignment);
        if alignment != self.alignment {
            let previous = self.microphone.tap(self.alignment);
            blend(&previous, &mut delayed, &mut 0., 1.);
            self.alignment = alignment;
        }
        self.microphone.push(*mic);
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
        let reset = reference.as_ref().is_some_and(|r| r.reset);
        self.disconnected_hops = if connected {
            0
        } else {
            self.disconnected_hops.saturating_add(1)
        };
        let apply_aec =
            !std::mem::take(&mut self.warming_up) && (connected || self.disconnected_hops <= 3);
        if reset {
            echo.reset_reference();
        }
        let render = reference.as_ref().map_or(&[0.0; HOP], |r| &r.samples);
        let processed = echo.process(render, &delayed);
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
    lag: f64,
    target_lag: f64,
    last_late: Option<Instant>,
    last_output: Option<(Instant, f64)>,
    gap: usize,
    next_input: Option<Instant>,
    running: bool,
    error: f64,
    integral: f64,
}

impl ReferenceClock {
    // At steady state the NEXT unconsumed input sample should be 21 ms
    // older than the current mic hop. One additional half-sinc of history
    // sits in the converter. The delayed mic itself is 25 ms old.
    // A monitor delivering three 10 ms packets at once needs 20 ms of
    // lead plus headroom for clock correction. This fits inside the
    // existing 25 ms microphone delay at normal playback rates.
    const LAG: f64 = 0.021;
    const MAX_LAG: f64 = 0.060;

    fn new(rate: usize) -> Result<Self> {
        let converter =
            SincFixedOut::new(RATE as f64 / rate as f64, 1.01, sinc_parameters(), HOP, 1)?;
        let scratch = vec![0.0; converter.input_frames_max()];
        Ok(Self {
            converter,
            scratch,
            rate,
            lag: Self::LAG,
            target_lag: Self::LAG,
            last_late: None,
            last_output: None,
            gap: 0,
            next_input: None,
            running: false,
            error: 0.0,
            integral: 0.0,
        })
    }

    fn pause(&mut self) -> Result<()> {
        self.converter.reset();
        self.running = false;
        self.gap = 0;
        self.next_input = None;
        self.error = 0.0;
        // A missing callback changes alignment, but the reopened stream
        // still reads the same oscillator until the device changes.
        self.converter
            .set_resample_ratio_relative(1.0 - self.integral, false)?;
        Ok(())
    }

    fn block(&self, samples: Frame, reset: bool) -> Render {
        // Keep the acoustic path causal on devices whose loopback consistently
        // arrives later than the normal 25 ms microphone buffer can cover.
        let extra = ((self.lag - Self::LAG) * RATE as f64).round() as usize;
        Render {
            samples,
            reset,
            alignment: (ALIGNMENT_SAMPLES + extra).min(MAX_ALIGNMENT),
        }
    }

    // Read the packet for this microphone sample, independent of how many
    // callbacks ran before the worker woke up. Never wait for a late packet.
    fn read(
        &mut self,
        input: &mut Consumer<stamp::Sample>,
        render: &mut Frame,
        mic: Instant,
    ) -> Result<bool> {
        render.fill(0.);
        // A late packet may still contain samples whose slot was filled
        // with zero on the last tick. Never play those samples a second time.
        if self.gap > 0
            && let Some(next) = self.next_input
            && let Ok(first) = input.peek()
        {
            let late =
                (stamp::seconds(next, first.time(self.rate)) * self.rate as f64).round() as usize;
            let discard = late.min(self.gap).min(input.slots());
            // Only a packet that actually arrived late can justify more
            // buffering. A lost packet, or a single hiccup, cannot.
            let overlap = late.min(self.gap) as f64 / self.rate as f64;
            if overlap > 0.001
                && self.last_late.replace(mic).is_some_and(|previous| {
                    mic.saturating_duration_since(previous) < Duration::from_millis(200)
                })
                && self.lag + overlap + 0.001 <= Self::MAX_LAG
            {
                self.target_lag = self.lag + overlap + 0.001;
                self.pause()?;
            } else if discard > 0 {
                input.read_chunk(discard)?.commit_all();
            }
        }
        let mut age = input
            .peek()
            .ok()
            .map_or(self.lag, |s| stamp::seconds(mic, s.time(self.rate)));
        if self.running && (age - self.lag).abs() > 0.008 {
            self.pause()?;
        }
        let mut count = self.converter.input_frames_next();
        let available = input.slots();
        let missing = count.saturating_sub(available);
        // Bridge a short underrun with silence only in the missing portion.
        // Leave the device rate, filter and speech state intact.
        if self.running && missing > 0 && self.gap + missing > self.rate * 45 / 1000 {
            self.pause()?;
            count = self.converter.input_frames_next();
        }
        if !self.running && available < count {
            return Ok(false);
        }
        let mut offset = age - self.lag;
        if !self.running {
            let history = count as f64 / self.rate as f64 - HOP as f64 / RATE as f64;
            let discard = (((age - self.target_lag - history) * self.rate as f64).round() as usize)
                .min(input.slots() - count);
            if discard > 0 {
                input.read_chunk(discard)?.commit_all();
                age = stamp::seconds(mic, input.peek()?.time(self.rate));
            }
            if age < self.target_lag + history - 0.5 / self.rate as f64 {
                return Ok(false);
            }
            // Some hosts deliver loopback in longer bursts. Accept a bounded
            // older origin if that is all that has arrived. Fix the new phase
            // once, rather than modulating the resampler on every callback.
            if age - history > Self::MAX_LAG {
                input.read_chunk(count)?.commit_all();
                return Ok(false);
            }
            self.lag = age - history;
            offset = 0.;
        }
        let take = count.min(input.slots());
        if take > 0 && stamp::discard_gap(input, take, self.rate)? > 0 {
            self.pause()?;
            return Ok(false);
        }
        let samples = &mut self.scratch[..count];
        samples[take..].fill(0.);
        let first = if take > 0 {
            stamp::read(input, &mut samples[..take], self.rate)?
        } else {
            self.next_input.unwrap_or(mic)
        };
        self.next_input = Some(first + stamp::duration(count, self.rate));
        self.gap = if take == count {
            0
        } else {
            self.gap + count - take
        };
        self.converter
            .process_into_buffer(&[&*samples], std::slice::from_mut(render), None)?;
        // Short gaps advance the echo history with silence. If the same
        // stream resumes in phase, keep its converged room filter.
        let reset = !self.running
            && self.last_output.is_none_or(|(time, lag)| {
                mic.saturating_duration_since(time) > Duration::from_millis(100)
                    || (self.lag - lag).abs() > 1.5 / self.rate as f64
            });
        self.last_output = Some((mic, self.lag));
        self.running = true;
        // Correct long-term sample clock error, ignoring short delivery bursts.
        self.error += 0.01 * (offset - self.error);
        self.integral = (self.integral + 0.00018 * self.error).clamp(-0.002, 0.002);
        let trim = (0.25 * self.error + self.integral).clamp(-0.002, 0.002);
        self.converter
            .set_resample_ratio_relative(1.0 - trim, true)?;
        Ok(reset)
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
    output: Producer<stamp::Sample>,
    errors: SyncSender<()>,
) -> Result<Stream>
where
    T: SizedSample + 'static,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let rate = config.sample_rate as usize;
    let mut clock = stamp::PacketClock::default();
    let mut capture = reference_audio(output, channels);
    let stream = device.build_input_stream(
        config,
        move |samples: &[T], info| {
            let packet = stamp::duration(samples.len() / channels, rate);
            let start = clock.start(Instant::now(), stamp::age(info), packet);
            capture(samples, start)
        },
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

fn reference_audio<T>(
    mut output: Producer<stamp::Sample>,
    channels: usize,
) -> impl FnMut(&[T], Instant) + Send
where
    T: SizedSample,
    f32: FromSample<T>,
{
    // Downmix before buffering and resampling. The timestamp is for sample zero.
    move |samples, start| {
        let frames = samples.chunks_exact(channels);
        let count = output.slots().min(frames.len());
        if let Ok(chunk) = output.write_chunk_uninit(count) {
            chunk.fill_from_iter(frames.enumerate().map(|(i, samples)| {
                let value = samples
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
                stamp::Sample::new(value, start, i)
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silent_render(reset: bool) -> Render {
        Render {
            samples: [0.; HOP],
            reset,
            alignment: ALIGNMENT_SAMPLES,
        }
    }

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
        capture(
            &[2.0_f32, -0.5, f32::NAN, -2.0, 0.75, f32::INFINITY],
            Instant::now(),
        );
        let mut mixed = [0.0; 3];
        stamp::read(&mut input, &mut mixed, RATE)?;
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
                        .map(|echo| echo.process(input, Some(silent_render(false))))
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
                        .map(|echo| echo.process(input, Some(silent_render(false))))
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
            let reference = (2..7).contains(&hop).then_some(silent_render(hop == 2));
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
            let start = Instant::now();
            for hop in 0..24 {
                let at = start + Duration::from_millis(hop as u64 * 10);
                // Three missing packets require re-priming, but the phase is unchanged.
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
                        at,
                    );
                    for i in 0..chunk {
                        left_output.push(stamp::Sample::new(a[i], at, i)).unwrap();
                        right_output.push(stamp::Sample::new(b[i], at, i)).unwrap();
                    }
                }
                let (mut mixed, mut a, mut b) = ([0.0; HOP], [0.0; HOP], [0.0; HOP]);
                let reset = mono.read(&mut mixed_input, &mut mixed, at)?;
                resets += usize::from(reset);
                assert_eq!(reset, left.read(&mut left_input, &mut a, at)?);
                assert_eq!(reset, right.read(&mut right_input, &mut b, at)?);
                for i in 0..HOP {
                    assert!((mixed[i] - (a[i] + b[i]) * 0.5).abs() < 1e-6);
                }
            }
            assert_eq!(resets, 1);
        }
        Ok(())
    }
    fn fill_input(
        tx: &mut Producer<stamp::Sample>,
        origin: Instant,
        from: usize,
        to: usize,
        rate: usize,
    ) -> Result<()> {
        tx.write_chunk_uninit(to - from)?.fill_from_iter(
            (from..to).map(|i| stamp::Sample::new((i % rate) as f32 / rate as f32, origin, i)),
        );
        Ok(())
    }

    #[test]
    fn reference_uses_capture_time_even_when_worker_wakes_late() -> Result<()> {
        for rate in [44_100, 48_000, 96_000] {
            let origin = Instant::now();
            let mut clocks = [ReferenceClock::new(rate)?, ReferenceClock::new(rate)?];
            let mut rings = [RingBuffer::new(rate / 4), RingBuffer::new(rate / 4)];
            let mut sent = [0; 2];
            let mut restarts = 0;
            for hop in 0..200 {
                let t = origin + stamp::duration(hop * HOP, RATE);
                // Simulate the worker processing a backlog of mic hops with
                // substantially newer render samples already in the ring.
                let mut out = [[0.; HOP]; 2];
                for i in 0..2 {
                    let (tx, rx) = &mut rings[i];
                    let next = if i == 0 {
                        hop + 1
                    } else {
                        (hop / 5 + 1) * 5 + 3
                    };
                    let end = next * (rate / 100);
                    fill_input(tx, origin, sent[i], end, rate)?;
                    sent[i] = end;
                    let reset = clocks[i].read(rx, &mut out[i], t)?;
                    restarts += usize::from(reset);
                }
                assert_eq!(
                    out[0], out[1],
                    "callback order changed samples at {rate} Hz, hop {hop}"
                );
                if hop > 3 {
                    assert!(clocks.iter().all(|c| c.running));
                    let expected = ((hop as f64 * 0.01 - clocks[0].lag - 48. / rate as f64)
                        .rem_euclid(1.)) as f32;
                    if expected > 0.005 && expected < 0.995 {
                        assert!(
                            (out[0][0] - expected).abs() < 0.0002,
                            "timestamp {expected}, sample {}",
                            out[0][0]
                        );
                    }
                }
            }
            assert_eq!(restarts, 2);
            assert!(clocks.iter().all(|c| c.integral.abs() < 1e-6));
        }
        Ok(())
    }

    #[test]
    fn three_hop_loopback_bursts_match_on_time_delivery() -> Result<()> {
        for rate in [44_100, 48_000, 96_000] {
            let origin = Instant::now();
            let step = rate / 100;
            let mut clocks = [ReferenceClock::new(rate)?, ReferenceClock::new(rate)?];
            let mut queues = [RingBuffer::new(rate / 4), RingBuffer::new(rate / 4)];
            let mut sent = [0; 2];
            for i in 0..180 {
                let t = origin + stamp::duration(i * HOP, RATE);
                let mut reference = [[0.; HOP]; 2];
                for j in 0..2 {
                    let end = if j == 0 { i + 1 } else { (i + 1) / 3 * 3 } * step;
                    let (tx, rx) = &mut queues[j];
                    fill_input(tx, origin, sent[j], end, rate)?;
                    sent[j] = end;
                    let reset = clocks[j].read(rx, &mut reference[j], t)?;
                    assert_eq!(reset, i == 3);
                    assert_eq!(clocks[j].gap, 0);
                }
                assert_eq!(reference[0], reference[1], "{rate} Hz, hop {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_late_batches_keep_short_echo_paths_causal() -> Result<()> {
        let origin = Instant::now();
        for rate in [44_100, 48_000, 96_000] {
            for batch in [4, 5, 6] {
                let mut clock = ReferenceClock::new(rate)?;
                let (mut tx, mut rx) = RingBuffer::new(rate / 4);
                let mut processor = ReferenceProcessor::new();
                let mut sent = 0;
                let mut resets = 0;
                for i in 0..180 {
                    let end = (i + 1) / batch * batch * (rate / 100);
                    fill_input(&mut tx, origin, sent, end, rate)?;
                    sent = end;
                    let mut samples = [0.; HOP];
                    let reset = clock.read(
                        &mut rx,
                        &mut samples,
                        origin + stamp::duration(i * HOP, RATE),
                    )?;
                    resets += usize::from(reset);
                    let mic = std::array::from_fn(|j| (i * HOP + j) as f32 / RATE as f32);
                    let frame = processor.process(&mic, Some(clock.block(samples, reset)));
                    if i < 30 {
                        continue;
                    }
                    assert!(
                        clock.running && clock.gap == 0,
                        "{rate} Hz, batch {batch}, hop {i}"
                    );
                    let expected = ALIGNMENT_SAMPLES + (batch - 3) * HOP;
                    assert!(processor.alignment.abs_diff(expected) <= 2);
                    let first = i * HOP - processor.alignment - AEC_DELAY;
                    for (j, &sample) in frame.output.iter().enumerate() {
                        assert_eq!(sample, (first + j) as f32 / RATE as f32);
                    }
                    // The loopback ramp must be slightly newer than the mic
                    // even for a speaker almost touching the microphone.
                    let capture = (i * HOP - processor.alignment) as f32 / RATE as f32;
                    let lead = (samples[0] - capture + 0.5).rem_euclid(1.) - 0.5;
                    assert!((0.002..0.004).contains(&lead), "render lead {lead}");
                }
                assert_eq!(resets, 2);
            }
        }
        Ok(())
    }

    #[test]
    fn late_loopback_cancels_a_nearby_speaker_and_preserves_local_speech() -> Result<()> {
        let origin = Instant::now();
        let voice = speech_fixture()?;
        let mut seed = 0xb392_c507_u32;
        let speaker: Vec<_> = (0..4 * RATE)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as i32 as f32 * 1.0e-10
            })
            .collect();
        let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
        let mut clock = ReferenceClock::new(RATE)?;
        let mut processor = ReferenceProcessor::new();
        processor.attach()?;
        let mut dry = Vec::new();
        let mut wet = Vec::new();
        for i in 0..400 {
            // A 50 ms packet batch and a 1.5 ms acoustic path.
            if (i + 1) % 5 == 0 {
                let end = (i + 1) * HOP;
                let start = end - 5 * HOP;
                tx.write_chunk_uninit(5 * HOP)?.fill_from_iter(
                    (start..end).map(|j| stamp::Sample::new(speaker[j], origin, j)),
                );
            }
            let mic = std::array::from_fn(|j| {
                let t = i * HOP + j;
                let echo = t.checked_sub(72).map_or(0., |k| 0.3 * speaker[k]);
                let local = t.checked_sub(2 * RATE).and_then(|k| voice.get(k));
                echo + local.copied().unwrap_or_default()
            });
            let mut r = [0.; HOP];
            let reset = clock.read(&mut rx, &mut r, origin + stamp::duration(i * HOP, RATE))?;
            let frame = processor.process(&mic, clock.running.then(|| clock.block(r, reset)));
            dry.extend(frame.input);
            wet.extend(frame.output);
        }
        let power = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
        assert!(power(&wet[RATE..2 * RATE]) < 0.01 * power(&dry[RATE..2 * RATE]));
        let start = 2 * RATE + processor.alignment + AEC_DELAY;
        let projection = voice
            .iter()
            .zip(&wet[start..])
            .map(|(x, y)| x * y)
            .sum::<f32>();
        let gain = projection / power(&voice);
        assert!((0.7..1.1).contains(&gain), "local speech gain {gain}");
        Ok(())
    }

    #[test]
    fn only_a_short_in_phase_gap_keeps_the_room_filter() -> Result<()> {
        let origin = Instant::now();
        let mut clock = ReferenceClock::new(RATE)?;
        let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
        let mut resets = Vec::new();
        for i in 0..150 {
            if !(20..25).contains(&i) && !(60..90).contains(&i) {
                fill_input(&mut tx, origin, i * HOP, (i + 1) * HOP, RATE)?;
            }
            let mic = origin + stamp::duration(i * HOP, RATE);
            let mut r = [0.; HOP];
            if clock.read(&mut rx, &mut r, mic)? {
                resets.push(i);
            }
            assert_eq!(clock.block(r, false).alignment, ALIGNMENT_SAMPLES);
            if i == 40 || i == 110 {
                assert!(clock.running);
            }
        }
        assert_eq!(resets.len(), 2);
        assert_eq!(resets[0], 3);
        assert!(resets[1] >= 90);
        Ok(())
    }

    #[test]
    fn sustained_late_packets_do_not_starve_or_replay_stale_audio() -> Result<()> {
        let origin = Instant::now();
        for late in [0, 1, 2, 3, 4] {
            let mut clock = ReferenceClock::new(RATE)?;
            let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
            let mut restarts = 0;
            for i in 0..80 {
                let mic = origin + stamp::duration(i * HOP, RATE);
                if i >= late {
                    fill_input(
                        &mut tx,
                        origin,
                        (i - late) * HOP,
                        (i - late + 1) * HOP,
                        RATE,
                    )?;
                }
                let mut r = [0.; HOP];
                restarts += usize::from(clock.read(&mut rx, &mut r, mic)?);
                if i > late + 3 {
                    assert!(clock.running, "starved with {} ms arrival gap", late * 10);
                    let age = i as f32 / 100. - r[0];
                    assert!((0.012..=0.060).contains(&age), "{age}");
                }
            }
            assert_eq!(restarts, 1);
        }
        Ok(())
    }

    #[test]
    fn one_short_callback_keeps_the_filter_and_skips_delayed_samples() -> Result<()> {
        let origin = Instant::now();
        let mut clock = ReferenceClock::new(RATE)?;
        let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
        let mut sent = 0;
        let mut resets = 0;
        for i in 0..70 {
            let mic = origin + stamp::duration(i * HOP, RATE);
            let end = if i == 20 {
                i * HOP + clock.converter.input_frames_next()
                    - ((clock.lag * RATE as f64).round() as usize)
                    - 15
            } else {
                (i + 1) * HOP
            };
            // Mimic a delayed reference callback by withholding part of
            // a delivery, then catching up all at once.
            let end = if (18..=19).contains(&i) {
                18 * HOP + 40
            } else {
                end
            };
            fill_input(&mut tx, origin, sent, end, RATE)?;
            sent = end;
            let mut r = [0.; HOP];
            resets += usize::from(clock.read(&mut rx, &mut r, mic)?);
            if i >= 22 {
                let expected = i as f32 / 100. - ReferenceClock::LAG as f32 - 48. / RATE as f32;
                assert!(
                    (r[0] - expected).abs() < 0.00005,
                    "{i} {} != {expected}",
                    r[0]
                );
            }
        }
        assert_eq!(resets, 1);
        Ok(())
    }

    #[test]
    fn partial_start_and_future_packets_wait_without_consuming() -> Result<()> {
        let t = Instant::now();
        let mut clock = ReferenceClock::new(RATE)?;
        let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
        let mut render = [0.7; HOP];
        fill_input(&mut tx, t, 0, HOP, RATE)?;
        assert!(!clock.read(&mut rx, &mut render, t + Duration::from_millis(25))?);
        assert_eq!(rx.slots(), HOP);
        assert_eq!(render, [0.; HOP]);
        fill_input(&mut tx, t, HOP, 2 * HOP, RATE)?;
        assert!(!clock.read(&mut rx, &mut render, t)?);
        assert_eq!(rx.slots(), 2 * HOP);
        assert!(clock.read(&mut rx, &mut render, t + Duration::from_millis(25))?);
        Ok(())
    }

    #[test]
    fn sample_clock_trim_tracks_opposite_directions_without_restarting() -> Result<()> {
        for rate in [44_100, 48_000, 96_000] {
            for ppm in [-350., 350.] {
                let actual = rate as f64 * (1. + ppm * 1e-6);
                let mut clock = ReferenceClock::new(rate)?;
                let origin = Instant::now();
                let (mut tx, mut rx) = RingBuffer::new(rate / 4);
                let mut sent = 0;
                let mut resets = 0;
                for i in 0..3200 {
                    let now = origin + stamp::duration(i * HOP, RATE);
                    let end = (((i + 1) as f64 * 0.01) * actual).floor() as usize;
                    let at = origin + Duration::from_secs_f64(sent as f64 / actual);
                    tx.write_chunk_uninit(end - sent)?
                        .fill_from_iter((0..end - sent).map(|i| stamp::Sample::new(0.25, at, i)));
                    sent = end;
                    let mut r = [0.; HOP];
                    resets += usize::from(clock.read(&mut rx, &mut r, now)?);
                    if i > 10 {
                        assert!((r[0] - 0.25).abs() < 0.001);
                        assert!(rx.slots() < rate / 20);
                    }
                }
                assert_eq!(resets, 1);
                assert!(
                    (clock.integral - ppm * 1e-6).abs() < 80e-6,
                    "{rate} Hz, {ppm} ppm, trim {}",
                    clock.integral
                );
            }
        }
        Ok(())
    }

    #[test]
    fn dropped_capture_does_not_replay_stale_microphone_or_render() -> Result<()> {
        let t = Instant::now();
        let (mut tx, rx) = RingBuffer::new(RATE / 4);
        fill_input(&mut tx, t, 0, HOP * 4, RATE)?;
        let mut processor = ReferenceProcessor::new();
        processor.attach()?;
        let mut state = EchoReference {
            enabled: true,
            processor: Some(processor),
            current: Some(ReferenceStream {
                input: rx,
                errors: mpsc::channel().1,
                clock: ReferenceClock::new(RATE)?,
                primed: false,
            }),
            ..Default::default()
        };
        state.process_at(&[0.4; HOP], t + Duration::from_millis(25));
        assert_eq!(state.status(), EchoStatus::Receiving);
        state.capture_discontinuity()?;
        assert_eq!(state.status(), EchoStatus::Waiting);
        for i in 0..5 {
            let f = state
                .process_at(&[0.; HOP], t + Duration::from_millis(200 + i * 10))
                .unwrap();
            assert_eq!(f.output, [0.; HOP]);
            assert_eq!(f.input, f.output);
        }
        assert_eq!(state.current.unwrap().input.slots(), 0);
        Ok(())
    }
}
