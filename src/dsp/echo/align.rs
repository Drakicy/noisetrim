//! Estimate residual acoustic delay separately from packet/clock alignment.
//! The PHAT peak locates the direct path. A sliding fit tracks sub-sample
//! drift without repeatedly jumping the adaptive filter by a whole sample.
use super::{Frame, HOP, fft::Fft};
use anyhow::Result;
use realfft::num_complex::Complex32;
mod evidence;
mod monitor;
mod phase;
use evidence::{Candidates, Evidence};
use phase::PhaseCheck;

const SIZE: usize = 32768;
const WINDOW: usize = HOP * 16;
// Search two overlapping 510 ms windows. Reuse the same FFT, scanning
// older playback only while acquiring or after losing a reliable peak.
// This is past render history, not extra capture buffering.
const RANGE: usize = HOP * 51;
const EXTENSION: usize = HOP * 49;
const MAX_LAG: usize = RANGE + EXTENSION;
const HISTORY: usize = SIZE + EXTENSION;
const _: () = assert!(WINDOW + RANGE < SIZE);
const MARGIN: f32 = HOP as f32 * 0.5;
const PERIOD: usize = 8;
const FIT: usize = 12;
const MAX_DRIFT: f32 = 0.0007;

pub(super) struct Aligner {
    render: [Box<[f32]>; 2],
    energy: [f32; 2],
    mic: Box<[f32]>,
    fft: Fft,
    cross: Box<[Complex32]>,
    phase: usize,
    render_left: usize,
    scanning: bool,
    write: usize,
    scan: usize,
    frames: usize,
    since_hit: usize,
    shift: f32,
    drift: f32,
    estimates: [(f32, f32); FIT],
    count: usize,
    phase_check: PhaseCheck,
    candidates: Candidates,
    scan_side: usize,
    monitor_delay: Option<usize>,
    speaker_lag: usize,
    pub confidence: f32,
    pub corroborated: bool,
    pub motion: f32,
}
impl Aligner {
    pub fn new() -> Self {
        Self {
            render: std::array::from_fn(|_| vec![0.; HISTORY].into_boxed_slice()),
            energy: [0.; 2],
            mic: vec![0.; WINDOW].into_boxed_slice(),
            fft: Fft::new(SIZE),
            cross: vec![Complex32::default(); SIZE / 2 + 1].into_boxed_slice(),
            phase: 2,
            render_left: 0,
            scanning: false,
            write: 0,
            scan: 0,
            frames: 0,
            since_hit: 0,
            shift: 0.,
            drift: 0.,
            estimates: [(0., 0.); FIT],
            count: 0,
            phase_check: PhaseCheck::new(),
            candidates: Candidates::default(),
            scan_side: 0,
            monitor_delay: None,
            speaker_lag: 0,
            confidence: 0.,
            corroborated: false,
            motion: 0.,
        }
    }
    pub fn clear(&mut self) {
        for history in &mut self.render {
            history.fill(0.);
        }
        self.energy.fill(0.);
        self.mic.fill(0.);
        self.phase = 2;
        self.render_left = 0;
        self.scanning = false;
        self.write = 0;
        self.scan = 0;
        self.monitor_delay = None;
        self.speaker_lag = 0;
        self.frames = 0;
        self.since_hit = 0;
        self.shift = 0.;
        self.drift = 0.;
        self.count = 0;
        self.candidates = Candidates::default();
        self.corroborated = false;
        self.confidence = 0.;
        self.motion = 0.;
    }
    pub fn recent(&self) -> bool {
        self.corroborated && self.since_hit <= 4 * PERIOD
    }
    pub(super) fn suspend(&mut self) {
        // With the external speakers muted an unrelated talker can still
        // produce one peak near the old lag. Require fresh evidence before
        // treating it as confirmation and reintroducing a late tap.
        if self.since_hit >= 96 {
            self.corroborated = false;
        }
    }

    pub fn capture_gap(&mut self) {
        // A short interruption does not move the loudspeaker. Keep the
        // last delay as a hypothesis, with no samples or supporting votes.
        let shift = self.shift;
        self.clear();
        self.shift = shift;
    }
    fn observe(&mut self, lag: f32, quality: f32, evidence: Evidence) -> bool {
        let d = (lag - MARGIN).max(0.);
        let jump = (self.shift - d).abs() > 96.;
        if jump || !self.corroborated {
            // Moving the reference also resets a learned room response.
            // Keep the old path until separate observations agree.
            if !self.candidates.confirm(lag, evidence) {
                return false;
            }
            self.corroborated = true;
            self.motion = 0.;
            self.shift = d;
            self.drift = 0.;
            self.count = 0;
        }
        self.candidates = Candidates::default();
        self.speaker_lag = lag.round() as usize;
        self.since_hit = 0;
        self.confidence = self.confidence.max(quality.min(1.));
        let center = (WINDOW / 2 + 2 * HOP) as f32;
        // Treat steady device drift separately from microphone movement.
        let innovation = (d - (self.shift - center * self.drift)).abs();
        self.motion += 0.18 * (((innovation - 0.8) / 4.).clamp(0., 1.) - self.motion);
        if (d - self.shift).abs() > 12. {
            return false;
        }
        self.estimates.rotate_right(1);
        // Observations are centered half a window plus two processing hops ago.
        self.estimates[0] = (-center, d);
        self.count = (self.count + 1).min(FIT);
        if self.count >= 4 {
            let history = &self.estimates[..self.count];
            let t = history.iter().map(|p| p.0).sum::<f32>() / self.count as f32;
            let cov = history.iter().map(|p| (p.0 - t) * (p.1 - d)).sum::<f32>();
            let var = history.iter().map(|p| (p.0 - t).powi(2)).sum::<f32>();
            let fitted = (cov / var.max(1.)).clamp(-MAX_DRIFT, MAX_DRIFT);
            let mut offsets = [0.; FIT];
            for (dst, (x, y)) in offsets.iter_mut().zip(history) {
                *dst = y - x * fitted;
            }
            offsets[..self.count].sort_unstable_by(f32::total_cmp);
            let center = (offsets[self.count / 2] + offsets[(self.count - 1) / 2]) * 0.5;
            // Do not chase tiny changes in the room response or clock noise.
            self.drift = if fitted.abs() < 0.000006 { 0. } else { fitted };
            self.shift =
                (self.shift + (center - self.shift).clamp(-0.75, 0.75)).clamp(0., MAX_LAG as f32);
        }
        jump
    }
    fn locate(&mut self) -> Result<bool> {
        let mut peak = 0.0f32;
        for (f, other) in self.fft.bins.iter_mut().zip(&self.cross) {
            *f = *other * f.conj();
            peak = peak.max(f.norm_sqr());
        }
        if peak < 1e-14 {
            return Ok(false);
        }
        let floor = 0.001 * peak.sqrt() + 1e-12;
        for f in &mut self.fft.bins {
            *f /= f.norm() + floor;
        }
        self.fft.inverse()?;
        let corr = &self.fft.time[SIZE - WINDOW - RANGE..=SIZE - WINDOW];
        let (mut max, mut pos, mut energy) = (0., 0, 0.);
        for (i, &sample) in corr.iter().enumerate() {
            energy += sample * sample;
            if sample.abs() > max {
                max = sample.abs();
                pos = i;
            }
        }
        let rms = (energy / corr.len() as f32).sqrt();
        self.monitor_delay = self.detect_monitor(max, rms);
        if self.monitor_delay.is_some() {
            // The mic leads playback. Release any speaker hold and stop
            // subtracting the old room until the forward path is proven.
            let reset = self.corroborated || self.confidence > 0.;
            self.candidates = Candidates::default();
            self.confidence = 0.;
            self.corroborated = false;
            self.motion = 0.;
            self.shift = 0.;
            self.drift = 0.;
            self.count = 0;
            return Ok(reset);
        }
        let ordinary = max >= 0.010 && max >= 8. * rms;
        if max < 0.005 || max < 6.5 * rms {
            return Ok(false);
        }
        let mut lag = (self.scan + RANGE - pos) as f32;
        if pos > 0 && pos < RANGE {
            let a = corr[pos - 1].abs();
            let b = corr[pos + 1].abs();
            lag += 0.5 * (a - b) / (2. * max - a - b + 1e-12);
        }
        let quality = max / (16. * rms);
        let acquiring = !self.corroborated || (self.shift - (lag - MARGIN).max(0.)).abs() > 96.;
        let evidence = if acquiring {
            // A weak peak can count toward acquisition only with supporting
            // waveform evidence. Keep the higher threshold for drift updates.
            let mut second = 0f32;
            for (i, &v) in corr.iter().enumerate() {
                if i.abs_diff(pos) > HOP / 10 {
                    second = second.max(v.abs());
                }
            }
            Evidence::measure(
                &self.mic,
                &self.render[self.scan_side],
                self.write,
                lag.round() as usize,
                max / (second + 1e-10),
                quality,
                (self.confidence == 0.).then_some(&mut self.phase_check),
            )?
        } else if ordinary {
            Evidence::default()
        } else {
            return Ok(false);
        };
        Ok(self.observe(lag, quality, evidence))
    }
    pub fn track(&mut self, mic: &Frame, render: &Frame, side: &Frame) -> Result<bool> {
        let n = HOP.min(HISTORY - self.write);
        for (channel, block) in [render, side].into_iter().enumerate() {
            let history = &mut self.render[channel];
            history[self.write..self.write + n].copy_from_slice(&block[..n]);
            history[..HOP - n].copy_from_slice(&block[n..]);
            let power = block.iter().map(|x| x * x).sum::<f32>();
            self.energy[channel] += 0.12 * (power - self.energy[channel]);
        }
        self.write = (self.write + HOP) % HISTORY;
        self.frames = self.frames.saturating_add(1);
        self.since_hit = self.since_hit.saturating_add(1);
        self.mic.copy_within(HOP.., 0);
        self.mic[WINDOW - HOP..].copy_from_slice(mic);
        for p in &mut self.estimates[..self.count] {
            p.0 -= HOP as f32;
        }
        if self.count > 0 && self.estimates[0].0 < -96000. {
            self.drift = 0.;
            self.count = 0;
        }
        self.confidence *= 0.996;
        if self.confidence < 0.15 {
            self.corroborated = false;
        }
        self.candidates.tick();
        // A silent loopback can still deliver a packet every hop. Once
        // the entire history is zero the correlation is known to be zero.
        self.render_left = if render.iter().chain(side).any(|&v| v != 0.) {
            HISTORY.div_ceil(HOP)
        } else {
            self.render_left.saturating_sub(1)
        };
        // Scan every 40 ms on startup or while validating a new path.
        // Leave enough hops to complete both forward FFTs and the inverse.
        let fast = !self.recent() && (self.frames < 260 || self.candidates.pending());
        self.phase = if fast && self.phase >= 3 {
            0
        } else {
            (self.phase + 1) % PERIOD
        };
        if self.phase == 0 {
            // Make one decision for all three phases, even if playback
            // starts or stops in the middle of a scan.
            self.scanning = self.render_left != 0;
        }
        // Spread the two forward FFTs and the inverse over three callbacks.
        let mut reset = false;
        match self.phase {
            _ if !self.scanning => {}
            0 => {
                if self.frames > RANGE / HOP
                    && self.since_hit > 4 * PERIOD
                    && !self.candidates.stay(self.scan)
                {
                    self.scan = EXTENSION - self.scan;
                }
                let start = (self.write + EXTENSION - self.scan) % HISTORY;
                let n = SIZE.min(HISTORY - start);
                // Estimate one physical delay. A phase-inverted stereo
                // source can be invisible in the mid channel.
                self.scan_side = usize::from(self.energy[1] > 2. * self.energy[0]);
                let reference = &self.render[self.scan_side];
                self.fft.time[..n].copy_from_slice(&reference[start..start + n]);
                self.fft.time[n..].copy_from_slice(&reference[..SIZE - n]);
                self.fft.forward()?;
                self.cross.copy_from_slice(&self.fft.bins);
                self.fft.time[..WINDOW].copy_from_slice(&self.mic);
                self.fft.time[WINDOW..].fill(0.);
            }
            1 => self.fft.forward()?,
            2 => reset = self.locate()?,
            _ => {}
        }
        Ok(reset)
    }

    /// Release late-monitor buffering while the speakers are muted. Keep
    /// tracking the path at the old internal delay for a fast restart.
    pub(super) fn idle(&self, bypassing: bool, suspended: bool, quality: f32) -> bool {
        if bypassing {
            suspended || !self.recent() && quality < 0.18
        } else {
            self.since_hit >= 96 && (suspended || self.render_left == 0)
        }
    }

    /// Wait only for playback which precedes the echo. The aligned
    /// reference already leaves up to 5 ms before the direct path. Spend
    /// 2 ms of that reserve on clock drift to avoid moving the microphone
    /// or resetting the adaptive filter on a small timing fluctuation.
    pub fn hold(&self, age: usize, held: usize, jumped: bool) -> usize {
        const MS: usize = HOP / 10;
        // A tentative peak can occur with independent speech in headphones.
        // It must not move the microphone before the path is corroborated.
        if self.monitor_delay.is_some() {
            return 0;
        }
        if !self.corroborated || self.confidence < 0.15 {
            return held.min(age);
        }
        let need = age.saturating_sub(self.shift as usize);
        let tolerance = if self.shift > 0. { 2 * MS } else { 0 };
        let confirmed = self.since_hit == 0 && self.count == 2;
        if !jumped && !confirmed && need <= held + tolerance {
            return held.min(age);
        }
        // Shorten the hold only after a confirmed change of acoustic path.
        (need.div_ceil(MS) * MS).min(age)
    }

    pub fn aligned(&mut self, advance: usize) -> [Frame; 2] {
        let x = self.render.each_ref().map(|history| {
            std::array::from_fn(|i| {
                let d =
                    (self.shift - advance as f32 + i as f32 * self.drift).clamp(0., MAX_LAG as f32);
                let j = self.write + HISTORY - HOP + i - d as usize;
                let newer = history[j % HISTORY];
                newer + d.fract() * (history[(j - 1) % HISTORY] - newer)
            })
        });
        self.shift = (self.shift + self.drift * HOP as f32).clamp(0., MAX_LAG as f32);
        x
    }

    #[cfg(test)]
    pub fn push(&mut self, mic: &Frame, render: &Frame) -> Result<(Frame, bool)> {
        let reset = self.track(mic, render, &[0.; HOP])?;
        Ok((self.aligned(0)[0], reset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::RATE;

    #[test]
    fn only_a_copy_that_reaches_playback_first_can_confirm_an_echo() -> Result<()> {
        use crate::dsp::butterworth::HighPass;
        let speech = hound::WavReader::new(std::io::Cursor::new(include_bytes!(
            "../../../tests/fixtures/voicebank/clean/p226_008.wav"
        )))?
        .into_samples::<i16>()
        .map(|v| v.map(|s| f32::from(s) / 32768.))
        .collect::<Result<Vec<_>, _>>()?;
        for ms in [1, 3, 7] {
            for monitor in [true, false] {
                let mut high = HighPass::new(80.);
                let mut align = Aligner::new();
                let mut registered = false;
                for (i, first) in speech.as_chunks::<HOP>().0.iter().enumerate() {
                    let second = std::array::from_fn(|j| {
                        (i * HOP + j)
                            .checked_sub(ms * HOP / 10)
                            .map_or(0., |k| speech[k])
                    });
                    let (local, remote) = if monitor {
                        (first, &second)
                    } else {
                        (&second, first)
                    };
                    let mut capture = local.map(|v| 0.6 * v);
                    high.process(&mut capture);
                    align.push(&capture, remote)?;
                    registered |= align.corroborated;
                }
                assert_eq!(registered, !monitor, "{ms} ms, monitoring = {monitor}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_tentative_delay_does_not_hold_a_headphone_call() {
        let mut a = Aligner::new();
        let age = 4 * HOP;
        let lag = 800.;
        // A PHAT observation unsupported by waveform evidence must not
        // change the delay, even when it is repeated.
        let no = Evidence::default();
        for _ in 0..24 {
            assert!(!a.observe(lag, 0.8, no));
            a.candidates.tick();
            assert_eq!(a.hold(age, 0, false), 0);
        }
        let mic: Vec<f32> = (0..WINDOW).map(|i| (i as f32 * 0.098).sin()).collect();
        let mut render = vec![0.; HISTORY];
        render[..WINDOW].copy_from_slice(&mic);
        let yes = Evidence::measure(&mic, &render, WINDOW, 0, 1.8, 0.8, None).unwrap();
        assert!(!a.observe(lag, 0.8, yes));
        assert_eq!(a.hold(age, 0, false), 0);
        for _ in 0..16 {
            a.candidates.tick();
        }
        assert!(a.observe(lag, 0.8, yes));
        assert!(a.corroborated);
        let held = a.hold(age, 0, true);
        assert!(held > 0 && held < age);
        // A later move to a long acoustic path can release the hold.
        let far = (age + HOP) as f32;
        assert!(!a.observe(far, 0.8, yes));
        assert_eq!(a.hold(age, held, false), held);
        for _ in 0..16 {
            a.candidates.tick();
        }
        assert!(a.observe(far, 0.8, yes));
        assert_eq!(a.hold(age, held, true), 0);
    }

    #[test]
    fn a_silent_reference_sleeps_and_resumes_on_a_complete_scan() -> Result<()> {
        let mut align = Aligner::new();
        let silence = [0.; HOP];
        for _ in 0..PERIOD - 2 {
            align.push(&silence, &silence)?;
        }
        assert_eq!(align.phase, 0);
        // Resuming in phase 1 must not use a previous scan's spectrum.
        let impulse = std::array::from_fn(|i| f32::from(i == 0));
        align.push(&silence, &impulse)?;
        assert!(!align.scanning);
        for _ in 1..PERIOD {
            align.push(&silence, &silence)?;
        }
        assert!(align.scanning);
        for _ in 0..HISTORY.div_ceil(HOP) + PERIOD {
            align.push(&silence, &silence)?;
        }
        assert!(!align.scanning);
        Ok(())
    }

    #[test]
    fn follows_short_and_long_paths_across_ring_wraps() -> Result<()> {
        let mut align = Aligner::new();
        let mut seed = 0x833f_a13b_u32;
        let signal: Vec<_> = (0..9 * RATE)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as i32 as f32 * 1e-10
            })
            .collect();
        for (i, render) in signal.as_chunks::<HOP>().0.iter().enumerate() {
            let lag = [2016, 34341, 8712][i / 300];
            let mic = std::array::from_fn(|k| {
                (i * HOP + k)
                    .checked_sub(lag)
                    .map_or(0., |j| signal[j] * 0.4)
            });
            let (aligned, _) = align.push(&mic, render)?;
            if i % 300 > 150 {
                assert!(align.corroborated);
                assert!((align.shift + MARGIN - lag as f32).abs() < 0.2);
                let j = i * HOP - lag + MARGIN as usize;
                let error: f32 = aligned
                    .iter()
                    .zip(&signal[j..])
                    .map(|(x, y)| (x - y).powi(2))
                    .sum();
                assert!(error < 0.01, "hop {i}, squared error {error}");
            }
        }
        Ok(())
    }
}
