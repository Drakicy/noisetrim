use std::time::Duration;

use rubato::{Resampler, SincFixedOut};

#[cfg(any(target_os = "windows", target_os = "linux"))]
use cpal::HostId;

use super::*;
use crate::{
    dsp::{
        Delay, EchoFrame, blend,
        echo::{EchoCancellation, ReferenceChange},
    },
    resample::sinc_parameters,
};

/// Tracks speaker capture independently of the microphone worker.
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
            processor.echo_mix = 0.;
            processor.warming_up = true;
            if let Some(echo) = &mut processor.echo {
                // The next clock read still requests a full reset after
                // a long gap or if the stream resumes out of phase.
                echo.capture_gap();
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
        if !self.enabled && self.delay_mix.unwrap_or_default() == 0. {
            return None;
        }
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
            processor.alignment = 0;
        }
        if processor.echo.is_none() && self.current.is_some() {
            self.current = None;
            self.monitor = None;
        }
        if self.enabled || *delay_mix > 0.0 {
            let mut input_mix = *delay_mix;
            blend(mic, &mut frame.input, &mut input_mix, target_mix);
            blend(mic, &mut frame.output, delay_mix, target_mix);
            if !self.enabled {
                frame.hint = None;
            }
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
    side: Frame,
    change: ReferenceChange,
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

// Keep history only for late monitors. On-time playback uses the current
// microphone frame directly, with no delay at either AEC stage.
const MAX_ALIGNMENT: usize = crate::dsp::MAX_ECHO_HOLD;

struct ReferenceProcessor {
    echo: Option<Box<EchoCancellation>>,
    microphone: Delay,
    alignment: usize,
    render_age: usize,
    echo_mix: f32,
    disconnected_hops: usize,
    warming_up: bool,
    bypass: bool,
}

impl ReferenceProcessor {
    fn new() -> Self {
        Self {
            echo: None,
            microphone: Delay::new(MAX_ALIGNMENT),
            alignment: 0,
            render_age: 0,
            echo_mix: 0.0,
            disconnected_hops: 0,
            warming_up: false,
            bypass: false,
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
        self.bypass = false;
        self.disconnected_hops = 0;
        // Crossfade onto a newly connected reference.
        self.warming_up = true;
    }

    fn process(&mut self, mic: &Frame, reference: Option<Render>) -> EchoFrame {
        let connected = reference.is_some();
        let change = reference
            .as_ref()
            .map_or(ReferenceChange::Continuous, |r| r.change);
        self.disconnected_hops = if connected {
            0
        } else {
            self.disconnected_hops.saturating_add(1)
        };
        let apply_aec =
            !std::mem::take(&mut self.warming_up) && (connected || self.disconnected_hops <= 3);
        if let Some(r) = &reference {
            self.render_age = r.alignment;
        } else if self.disconnected_hops > 3 {
            self.render_age = 0;
        }
        let Some(echo) = &mut self.echo else {
            self.microphone.push(*mic);
            self.alignment = 0;
            return EchoFrame {
                pending: 0,
                alignment: 0,
                hint: None,
                input: *mic,
                output: *mic,
            };
        };
        let render = reference.as_ref().map_or(&[0.0; HOP], |r| &r.samples);
        let side = reference.as_ref().map_or(&[0.0; HOP], |r| &r.side);
        let synced = self.microphone.tap(self.render_age, mic);
        let previous = echo.reanchor(change, self.render_age, self.alignment, self.bypass);
        let tracked = echo.track(render, side, &synced, self.render_age, previous);
        let alignment = tracked.as_ref().map_or(0, |(_, hold, _)| *hold);
        let mut dry = self.microphone.advance(mic, self.alignment, alignment);
        self.alignment = alignment;
        let processed = tracked.and_then(|(aligned, _, _)| echo.cancel(&aligned, &dry));
        let mut hint = None;
        let mut output = match processed {
            Ok(mut cleaned) => {
                if connected && apply_aec {
                    hint = echo.speech();
                }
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
        // With the external speakers off there is no need to delay a
        // local reply. Crossfade between microphone taps, keeping the
        // learned room response and its internal timing for unmute.
        let idle = alignment > 0 && self.echo.as_ref().is_some_and(|e| e.idle(self.bypass));
        if self.bypass || idle {
            let mut in_mix = f32::from(!self.bypass);
            let mut out_mix = in_mix;
            blend(mic, &mut dry, &mut in_mix, f32::from(!idle));
            blend(mic, &mut output, &mut out_mix, f32::from(!idle));
            if idle {
                hint = None;
            }
        }
        self.bypass = idle;
        EchoFrame {
            pending: if idle {
                alignment.min(crate::dsp::DELAY_SAMPLES)
            } else {
                alignment
            },
            alignment: if idle { 0 } else { alignment },
            input: dry,
            output,
            hint,
        }
    }
}

// The native tap reads through the playback clock's reserve. A complete
// clock read can still lack the newest part of a render frame, for example
// when 128-sample monitor packets feed 480-sample microphone blocks.
#[derive(Default)]
struct Shortfall {
    remaining: usize,
    count: usize,
    peak: usize,
}

impl Shortfall {
    fn observe(&mut self, late: usize, held: usize) -> Option<usize> {
        const MS: usize = RATE / 1000;
        self.remaining = self.remaining.saturating_sub(1);
        // Ignore fractional clock corrections. The ordinary gap detector
        // handles underruns over 1 ms beyond the clock reserve. This path
        // must never extend the denoiser's 50 ms delay budget.
        let small = late.saturating_sub(held);
        let reserve = (ReferenceClock::LAG * RATE as f64).round() as usize;
        // Before the first substantial hold, detect a repeated short
        // tail even on devices with 64 or 128 sample packets. Once a
        // full reserve plus one millisecond has already been covered,
        // tolerate drift within that reserve: re-anchoring the reader
        // also disturbs the converged echo filter.
        let threshold = if held >= reserve + MS {
            reserve
        } else {
            MS / 8
        };
        if late > crate::dsp::DELAY_SAMPLES || !(threshold..=reserve + MS + 1).contains(&small) {
            return None;
        }
        if self.remaining == 0 {
            self.count = 0;
            self.peak = 0;
        }
        self.remaining = RATE / HOP / 5;
        self.count += 1;
        self.peak = self.peak.max(late);
        // Require five shortfalls less than 200 ms apart. Round the new
        // origin once to avoid extra resets from tiny differences in phase.
        (self.count >= 5).then(|| self.peak.div_ceil(MS) * MS)
    }
}

struct ReferenceClock {
    shortfall: Shortfall,
    converter: Option<SincFixedOut<f32>>,
    phase: f64,
    scratch: Vec<f32>,
    side: Frame,
    rate: usize,
    lag: f64,
    target_lag: f64,
    last_late: Option<Instant>,
    last_output: Option<(Instant, f64)>,
    last_alignment: usize,
    recheck: bool,
    timely: usize,
    gap: usize,
    next_input: Option<Instant>,
    running: bool,
    error: f64,
    integral: f64,
}

impl ReferenceClock {
    // Small reserve on the *playback* clock to absorb independent clock
    // drift. No microphone samples are held for this reserve.
    const LAG: f64 = 0.0015;
    const HISTORY: usize = RATE / 1000;
    const MAX_LAG: f64 = 0.060;

    fn new(rate: usize) -> Result<Self> {
        let converter = (rate != RATE)
            .then(|| SincFixedOut::new(RATE as f64 / rate as f64, 1.01, sinc_parameters(), HOP, 2))
            .transpose()?;
        let scratch = vec![
            0.0;
            2 * converter
                .as_ref()
                .map_or(Self::HISTORY, Resampler::input_frames_max)
        ];
        Ok(Self {
            converter,
            phase: 0.,
            scratch,
            side: [0.; HOP],
            rate,
            lag: Self::LAG,
            target_lag: Self::LAG,
            last_late: None,
            last_output: None,
            last_alignment: 0,
            recheck: false,
            timely: 0,
            shortfall: Shortfall::default(),
            gap: 0,
            next_input: None,
            running: false,
            error: 0.0,
            integral: 0.0,
        })
    }

    fn max_lag(&self) -> f64 {
        // At 48 kHz a 60 ms packet can miss the microphone deadline by
        // a single sample. Leave room for that packet plus the reserve.
        if self.rate == RATE {
            MAX_ALIGNMENT as f64 / RATE as f64
        } else {
            Self::MAX_LAG
        }
    }

    fn input_frames_next(&self) -> usize {
        if let Some(converter) = &self.converter {
            converter.input_frames_next()
        } else if self.running {
            HOP.saturating_add_signed(self.phase.round() as isize)
        } else {
            // Reserve one sample for linear interpolation.
            HOP + 1
        }
    }

    fn pause(&mut self) -> Result<()> {
        self.running = false;
        self.timely = 0;
        self.shortfall = Shortfall::default();
        self.gap = 0;
        self.next_input = None;
        self.error = 0.0;
        self.phase = 0.0;
        // A missing callback changes alignment, but the reopened stream
        // still reads the same oscillator until the device changes.
        if let Some(converter) = &mut self.converter {
            converter.reset();
            converter.set_resample_ratio_relative(1.0 - self.integral, false)?;
        }
        Ok(())
    }

    fn alignment(&self) -> usize {
        let delay = if self.rate == RATE {
            // At 48 kHz read through the clock reserve into the newest
            // complete block. A repeated gap still needs actual lookahead.
            if (self.lag - self.target_lag).abs() <= 0.51 / RATE as f64 {
                self.target_lag - Self::LAG
            } else {
                self.lag
            }
        } else if self.lag > Self::LAG + 0.5 / self.rate as f64 {
            self.lag + 48. / self.rate as f64
        } else {
            0.
        };
        ((delay * RATE as f64).round() as usize).min(MAX_ALIGNMENT)
    }

    fn block(&self, samples: Frame, reset: bool) -> Render {
        Render {
            samples,
            side: self.side,
            change: if !reset {
                ReferenceChange::Continuous
            } else if self.recheck {
                ReferenceChange::Recheck
            } else {
                ReferenceChange::Restart
            },
            // A pause may already have changed the target. Keep the old
            // tap until the next complete read sets a new origin.
            alignment: self.last_alignment,
        }
    }

    // At the processing rate the final samples of this microphone block
    // are normally already present in the monitor queue. Interpolate at
    // the capture timestamps without imposing a half-kernel group delay.
    // This is a read-only tap. The clock below advances the queue once.
    fn native(
        &mut self,
        input: &mut Consumer<stamp::Sample>,
        render: &mut Frame,
        age: f64,
        take: usize,
    ) -> Result<()> {
        let start = age * RATE as f64 - self.alignment() as f64;
        let wanted = (start.ceil() as usize).saturating_add(HOP + 2).max(take);
        let count = input.slots().min(wanted);
        if count == 0 {
            return Ok(());
        }
        let chunk = input.read_chunk(count)?;
        let (a, b) = chunk.as_slices();
        let sample = |i: usize| if i < a.len() { a[i] } else { b[i - a.len()] };
        // A hole beyond the already checked clock input cannot be spliced
        // into this block. It will be handled when the clock reaches it.
        let span = stamp::seconds(sample(count - 1).time(RATE), sample(0).time(RATE));
        let end = if (span - (count - 1) as f64 / RATE as f64).abs() >= 0.001 {
            take.min(count)
        } else {
            count
        };
        // A slowly drifting clock can move the next tap a few samples
        // before the queue head. Keep 1 ms of consumed stereo input for
        // interpolation. Never carry it across a missing packet or reset.
        let prefix = if start < -0.5
            && self.running
            && self.gap == 0
            && self
                .next_input
                .is_some_and(|t| stamp::seconds(sample(0).time(RATE), t).abs() < 0.00025)
        {
            Self::HISTORY
        } else {
            0
        };
        let (left, right) = self.scratch.split_at_mut(Self::HISTORY);
        let point = |n: usize| {
            if n < prefix {
                (left[n], right[n])
            } else {
                let v = sample(n - prefix);
                (v.value, v.side)
            }
        };
        for (i, dst) in render.iter_mut().enumerate() {
            let at = start + i as f64 * (1. + self.integral) + prefix as f64;
            if at < -0.5 || at >= (end + prefix) as f64 {
                continue;
            }
            let n = at as usize;
            let newer = point((n + 1).min(end + prefix - 1));
            let older = point(n);
            let weight = (at - n as f64).max(0.) as f32;
            *dst = older.0 + (newer.0 - older.0) * weight;
            self.side[i] = older.1 + (newer.1 - older.1) * weight;
        }
        // Shorter reads have a gap, so their history cannot be reused.
        if take >= Self::HISTORY {
            for j in 0..Self::HISTORY {
                let last = sample(take - Self::HISTORY + j);
                left[j] = last.value;
                right[j] = last.side;
            }
        }
        Ok(())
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
        self.side.fill(0.);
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
                && self.lag + overlap + Self::LAG <= self.max_lag()
            {
                self.target_lag = self.lag + overlap + Self::LAG;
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
        let available = input.slots();
        if self.running && self.rate == RATE && age >= 0. {
            let due = (age * RATE as f64 + HOP as f64).round() as usize;
            let late = if self.gap == 0 && available > 0 {
                due.saturating_sub(available)
            } else {
                0
            };
            if let Some(target) = self.shortfall.observe(late, self.alignment()) {
                self.target_lag = Self::LAG + target as f64 / RATE as f64;
                self.pause()?;
            }
        }
        // A temporary burst must not impose a permanent microphone hold.
        // Demand two full seconds of complete on-time packets, including
        // the worst callback in that period. Re-anchor only once.
        if self.running && self.rate == RATE && self.alignment() > 0 {
            let end = age * RATE as f64 + HOP as f64;
            if age >= 0. && available as f64 + 0.5 >= end {
                self.timely += 1;
                if self.timely >= 2 * RATE / HOP {
                    self.target_lag = Self::LAG;
                    self.pause()?;
                }
            } else {
                self.timely = 0;
            }
        }
        let mut count = self.input_frames_next();
        let missing = count.saturating_sub(available);
        // Bridge a short underrun with silence only in the missing portion.
        // Leave the device rate, filter and speech state intact.
        if self.running && missing > 0 && self.gap + missing > self.rate * 60 / 1000 {
            self.pause()?;
            count = self.input_frames_next();
        }
        if !self.running && available < count {
            // A stopped stream may end in less than a full packet. Drop
            // only samples too old ever to participate in a new origin.
            let expired = ((age - self.max_lag()) * self.rate as f64) as usize;
            if expired.min(available) > 0 {
                input.read_chunk(expired.min(available))?.commit_all();
            }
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
            if age - history > self.max_lag() {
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
        let first = if let Some(converter) = &mut self.converter {
            let (samples, side) = self.scratch[..2 * count].split_at_mut(count);
            samples[take..].fill(0.);
            side[take..].fill(0.);
            let first = if take > 0 {
                stamp::read_channels(
                    input,
                    &mut samples[..take],
                    Some(&mut side[..take]),
                    self.rate,
                )?
            } else {
                self.next_input.unwrap_or(mic)
            };
            converter.process_into_buffer(
                &[&*samples, &*side],
                &mut [render, &mut self.side],
                None,
            )?;
            first
        } else if take > 0 {
            self.native(input, render, age, take)?;
            let first = input.peek()?.time(self.rate);
            input.read_chunk(take)?.commit_all();
            first
        } else {
            self.next_input.unwrap_or(mic)
        };
        self.next_input = Some(first + stamp::duration(count, self.rate));
        self.gap = if take == count {
            0
        } else {
            self.gap + count - take
        };
        // Short gaps advance the echo history with silence. If the same
        // stream resumes in phase, keep its converged room filter.
        let reset = !self.running
            && self.last_output.is_none_or(|(time, lag)| {
                mic.saturating_duration_since(time) > Duration::from_millis(100)
                    || (self.lag - lag).abs() > 1.5 / self.rate as f64
            });
        // The native clock can move to a later tap with only one or two
        // intervening silence blocks. This is still the same device. Keep
        // its learned room response as a hypothesis, never its audio.
        self.recheck = reset
            && self.rate == RATE
            && self.alignment() > self.last_alignment
            && self.last_output.is_some_and(|(previous, _)| {
                mic.checked_duration_since(previous)
                    .is_some_and(|elapsed| elapsed <= Duration::from_millis(32))
            });
        self.last_alignment = self.alignment();
        self.last_output = Some((mic, self.lag));
        self.running = true;
        // Correct long-term sample clock error, ignoring short delivery bursts.
        self.error += 0.01 * (offset - self.error);
        self.integral = (self.integral + 0.00018 * self.error).clamp(-0.002, 0.002);
        let trim = (0.25 * self.error + self.integral).clamp(-0.002, 0.002);
        if let Some(converter) = &mut self.converter {
            converter.set_resample_ratio_relative(1.0 - trim, true)?;
        } else {
            // Keep fractional queue advances across packet boundaries.
            self.phase += HOP as f64 * trim - self.phase.round();
        }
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
    // Keep stereo playback in mid/side form on a single sample clock.
    // Centred speech has a silent side channel and uses only one filter.
    let clean = |sample: &T| {
        let v = sample.to_sample::<f32>();
        if v.is_finite() { v.clamp(-1., 1.) } else { 0. }
    };
    move |samples, start| {
        let frames = samples.chunks_exact(channels);
        let count = output.slots().min(frames.len());
        if let Ok(chunk) = output.write_chunk_uninit(count) {
            chunk.fill_from_iter(frames.enumerate().map(|(i, samples)| {
                if let [l, r] = samples {
                    let (l, r) = (clean(l), clean(r));
                    let mut sample = stamp::Sample::new((l + r) * 0.5, start, i);
                    sample.side = (l - r) * 0.5;
                    sample
                } else {
                    let mean = samples.iter().map(clean).sum::<f32>() / channels as f32;
                    stamp::Sample::new(mean, start, i)
                }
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
            side: [0.; HOP],
            change: if reset {
                ReferenceChange::Restart
            } else {
                ReferenceChange::Continuous
            },
            alignment: 0,
        }
    }

    pub(super) fn speech_fixture() -> Result<Vec<f32>> {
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
    fn missing_reference_leaves_the_microphone_undelayed() {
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
        assert_eq!(nonzero, [(HOP + 31, &0.3)]);
        echo.update(false, None, None, now);
        let leaving = echo.process(&[0.2; HOP]).expect("AEC fade");
        assert_eq!(leaving.output, [0.2; HOP]);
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
            for frame in speech.as_chunks::<HOP>().0 {
                let (processed, _) =
                    actual.process_frame(frame, params, false, |input| echo.process(input))?;
                let (expected, _) = dry.process(frame, params)?;
                assert_eq!(processed, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn live_switch_without_a_speaker_keeps_all_speech_samples() -> Result<()> {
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

                let (dry, _) = expected.process(frame, params)?;
                assert_eq!(processed, dry, "DPDFNet {denoise}, block {hop}");
                assert_eq!(
                    levels.stages[0],
                    [crate::dsp::rms(frame); 2],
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
            (false, true, 0),
            (true, false, 2_400),
            (true, true, 2_400),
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
        let expected = 2_400;
        for echo_cancel in [false, true] {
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
            assert_eq!(i, impulse * HOP + 31);
            assert_eq!(*sample, 0.03 * (impulse + 1) as f32);
            impulse += 1;
        }
        assert_eq!(impulse, 12);
        Ok(())
    }

    #[test]
    fn mid_and_side_match_independent_channel_clocks() -> Result<()> {
        for rate in [44_100, 48_000, 96_000] {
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
                    assert!((mono.side[i] - (a[i] - b[i]) * 0.5).abs() < 1e-6);
                }
            }
            assert_eq!(resets, 1);
        }
        Ok(())
    }
    pub(super) fn fill_input(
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
                    let age = if rate == RATE {
                        0.
                    } else {
                        clocks[0].lag + 48. / rate as f64
                    };
                    let expected = ((hop as f64 * 0.01 - age).rem_euclid(1.)) as f32;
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
    fn three_hop_loopback_bursts_match_on_time_delivery_at_the_same_phase() -> Result<()> {
        for rate in [44_100, 48_000, 96_000] {
            let origin = Instant::now();
            let step = rate / 100;
            let mut clocks = [ReferenceClock::new(rate)?, ReferenceClock::new(rate)?];
            let mut queues = [RingBuffer::new(rate / 4), RingBuffer::new(rate / 4)];
            let mut sent = [0; 2];
            // Feed the control clock in single hops at the measured phase
            // expected for the late three-hop monitor.
            clocks[0].target_lag = 0.02 + ReferenceClock::LAG;
            for i in 0..180 {
                let t = origin + stamp::duration(i * HOP, RATE);
                let mut reference = [[0.; HOP]; 2];
                for j in 0..2 {
                    let end = if j == 0 { i + 1 } else { (i + 1) / 3 * 3 } * step;
                    let (tx, rx) = &mut queues[j];
                    fill_input(tx, origin, sent[j], end, rate)?;
                    sent[j] = end;
                    let reset = clocks[j].read(rx, &mut reference[j], t)?;
                    if i >= 30 {
                        assert!(clocks[j].running && !reset);
                        assert_eq!(clocks[j].gap, 0);
                    }
                }
                if i >= 30 {
                    let max = reference[0]
                        .iter()
                        .zip(reference[1])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0., f32::max);
                    assert!(max < 0.0001, "{rate} Hz, hop {i}, error {max}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_late_batches_keep_short_echo_paths_causal() -> Result<()> {
        let origin = Instant::now();
        for rate in [44_100, 48_000, 96_000] {
            for batch in [2, 3, 4, 5, 6] {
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
                    let expected = (batch - 1) * HOP
                        + if rate == RATE {
                            0
                        } else {
                            ((ReferenceClock::LAG + 48. / rate as f64) * RATE as f64).round()
                                as usize
                        };
                    let age = clock.alignment();
                    assert!(
                        age.abs_diff(expected) <= 2,
                        "{rate} Hz, batch {batch}, age {age}, expected {expected}"
                    );
                    assert_eq!(frame.output, mic);
                    assert_eq!(processor.alignment, 0);
                    let capture = (i * HOP - age) as f32 / RATE as f32;
                    let lead = (samples[0] - capture + 0.5).rem_euclid(1.) - 0.5;
                    assert!(lead.abs() < 2. / RATE as f32, "render lead {lead}");
                }
                assert_eq!(resets, 2);
            }
        }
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
            assert_eq!(clock.block(r, false).alignment, 0);
            if i == 40 || i == 110 {
                assert!(clock.running);
            }
        }
        assert_eq!(resets.len(), 2);
        assert_eq!(resets[0], 1);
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
                    assert!((age - late as f32 * 0.01).abs() < 0.0001, "{age}");
                    if late == 0 {
                        assert_eq!(clock.block(r, false).alignment, 0);
                    }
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
                i * HOP + clock.input_frames_next()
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
                let expected = i as f32 / 100.;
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
    fn short_capture_gaps_recover_echo_but_leave_a_new_headphone_call_dry() -> Result<()> {
        let start = Instant::now();
        let (tx, rx) = RingBuffer::new(RATE / 4);
        let mut send = reference_audio(tx, 1);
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
        let mut seed = 0x7d13_af18_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i32 as f32 * 1.0e-10
        };
        let far: Vec<_> = (0..5 * RATE).map(|_| next()).collect();
        let mut dry = 0.;
        let mut wet = 0.;
        for (i, render) in far.as_chunks::<HOP>().0.iter().enumerate() {
            let at = start + stamp::duration(i * HOP, RATE);
            send(render, at);
            // Drop 40 ms of capture twice on the same path, then once
            // when the user switches to headphones with the same monitor.
            if (300..360).contains(&i) && (i - 300) % 20 < 4 {
                continue;
            }
            if matches!(i, 304 | 324 | 344) {
                state.capture_discontinuity()?;
            }
            let mic = std::array::from_fn(|k| match i {
                344..352 => 0.,
                352.. => 0.1 * next(),
                _ => (i * HOP + k).checked_sub(2016).map_or(0., |j| 0.4 * far[j]),
            });
            let frame = state.process_at(&mic, at).unwrap();
            if (312..320).contains(&i) || (332..340).contains(&i) {
                dry += frame.input.iter().map(|x| x * x).sum::<f32>();
                wet += frame.output.iter().map(|x| x * x).sum::<f32>();
            } else if i >= 344 {
                assert_eq!(frame.input, frame.output, "stale path at hop {i}");
            }
        }
        let reduction = 10. * (dry / wet).log10();
        eprintln!("Speaker attenuation 80–160 ms after dropped capture {reduction:.1} dB");
        assert!(reduction > 10.);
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

#[cfg(test)]
pub(super) mod replay;

#[cfg(test)]
mod timing;
