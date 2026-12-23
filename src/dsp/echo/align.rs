//! Estimate residual acoustic delay separately from packet/clock alignment.
//! The PHAT peak locates the direct path. A sliding fit tracks sub-sample
//! drift without repeatedly jumping the adaptive filter by a whole sample.
use super::{Frame, HOP, fft::Fft};
use anyhow::Result;
use realfft::num_complex::Complex32;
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
    render: Box<[f32]>,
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
    candidate: Option<(f32, usize)>,
    pub confidence: f32,
    pub corroborated: bool,
    pub motion: f32,
}
impl Aligner {
    pub fn new() -> Self {
        Self {
            render: vec![0.; HISTORY].into_boxed_slice(),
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
            candidate: None,
            confidence: 0.,
            corroborated: false,
            motion: 0.,
        }
    }
    pub fn clear(&mut self) {
        self.render.fill(0.);
        self.mic.fill(0.);
        self.phase = 2;
        self.render_left = 0;
        self.scanning = false;
        self.write = 0;
        self.scan = 0;
        self.frames = 0;
        self.since_hit = 0;
        self.shift = 0.;
        self.drift = 0.;
        self.count = 0;
        self.candidate = None;
        self.corroborated = false;
        self.confidence = 0.;
        self.motion = 0.;
    }
    pub fn recent(&self) -> bool {
        self.corroborated && self.since_hit <= 4 * PERIOD
    }
    fn observe(&mut self, lag: f32, quality: f32) -> bool {
        let d = (lag - MARGIN).max(0.);
        let jump = (self.shift - d).abs() > 96.;
        if jump || self.confidence < 0.15 {
            // Unrelated speakers and isolated onsets can give a large peak at
            // an arbitrary delay. Require independent evidence before moving
            // the entire reference and throwing away a converged filter.
            match self.candidate {
                Some((other, t)) if (other - lag).abs() <= 24. && (t >= 16 || quality >= 1.6) => {}
                Some((other, t)) if (other - lag).abs() <= 24. && t < 16 => {
                    return false;
                }
                _ => {
                    self.candidate = Some((lag, 0));
                    return false;
                }
            }
            self.corroborated = false;
            self.motion = 0.;
            self.shift = d;
            self.drift = 0.;
            self.count = 0;
        }
        self.candidate = None;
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
        self.corroborated |= self.count >= 2;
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
        if max < 0.010 || max < 8. * rms {
            return Ok(false);
        }
        let mut lag = (self.scan + RANGE - pos) as f32;
        if pos > 0 && pos < RANGE {
            let a = corr[pos - 1].abs();
            let b = corr[pos + 1].abs();
            lag += 0.5 * (a - b) / (2. * max - a - b + 1e-12);
        }
        Ok(self.observe(lag, max / (16. * rms)))
    }
    pub fn push(&mut self, mic: &Frame, render: &Frame) -> Result<(Frame, bool)> {
        let n = HOP.min(HISTORY - self.write);
        self.render[self.write..self.write + n].copy_from_slice(&render[..n]);
        self.render[..HOP - n].copy_from_slice(&render[n..]);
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
        if let Some((_, age)) = &mut self.candidate {
            *age += 1;
            if *age > 72 {
                self.candidate = None;
            }
        }
        // A silent loopback can still deliver a packet every hop. Once
        // the entire history is zero the correlation is known to be zero.
        self.render_left = if render.iter().any(|&v| v != 0.) {
            HISTORY.div_ceil(HOP)
        } else {
            self.render_left.saturating_sub(1)
        };
        self.phase = (self.phase + 1) % PERIOD;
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
                if self.frames > RANGE / HOP && self.since_hit > 4 * PERIOD {
                    self.scan = EXTENSION - self.scan;
                }
                let start = (self.write + EXTENSION - self.scan) % HISTORY;
                let n = SIZE.min(HISTORY - start);
                self.fft.time[..n].copy_from_slice(&self.render[start..start + n]);
                self.fft.time[n..].copy_from_slice(&self.render[..SIZE - n]);
                self.fft.forward()?;
                self.cross.copy_from_slice(&self.fft.bins);
                self.fft.time[..WINDOW].copy_from_slice(&self.mic);
                self.fft.time[WINDOW..].fill(0.);
            }
            1 => self.fft.forward()?,
            2 => reset = self.locate()?,
            _ => {}
        }
        let x = std::array::from_fn(|i| {
            let d = (self.shift + i as f32 * self.drift).clamp(0., MAX_LAG as f32);
            let j = self.write + HISTORY - HOP + i - d as usize;
            let newer = self.render[j % HISTORY];
            newer + d.fract() * (self.render[(j - 1) % HISTORY] - newer)
        });
        self.shift = (self.shift + self.drift * HOP as f32).clamp(0., MAX_LAG as f32);
        Ok((x, reset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::RATE;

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
