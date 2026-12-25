//! Constrained partitioned frequency-domain Kalman filter.
//! Estimate the uncertainty of each partition and spectral bin independently.
//! Adapt a shadow filter while speaking into a live microphone. The
//! foreground filter changes only after the shadow has proved better.
use super::{BINS, Frame, HOP, Spectrum, fft::Fft};
use anyhow::Result;
use realfft::num_complex::Complex32 as Bin;

pub(super) const PARTS: usize = 16;
const ZERO: Spectrum = [Bin::new(0., 0.); BINS];
type Bank = Box<[Spectrum]>;

struct Path {
    render: Bank,
    foreground: Bank,
    shadow: Bank,
    previous: Frame,
    variance: Vec<SpectrumPower>,
    ticks: usize,
    age: usize,
}

pub(super) struct Filter {
    paths: [Path; 2],
    head: usize,
    power: SpectrumPower,
    smoothed: [f32; 3],
    gain: f32,
    ticks: usize,
    noise: SpectrumPower,
    pub dominant: usize,
    pub trusted: bool,
    pub suspended: bool,
    misses: usize,
    pub quality: f32,
    pub render_age: usize,
}
type SpectrumPower = [f32; BINS];

fn bank() -> Bank {
    vec![ZERO; PARTS].into_boxed_slice()
}

impl Path {
    fn new() -> Self {
        Self {
            render: bank(),
            foreground: bank(),
            shadow: bank(),
            previous: [0.; HOP],
            ticks: 0,
            variance: vec![[0.; BINS]; PARTS],
            age: PARTS + 1,
        }
    }

    fn push(&mut self, fft: &mut Fft, head: usize, samples: &Frame) -> Result<f32> {
        let power = samples.iter().map(|x| x * x).sum::<f32>();
        if samples.iter().any(|x| x.abs() > 1e-6) {
            self.age = 0;
        } else if self.age <= PARTS {
            self.age += 1;
            if self.age > PARTS {
                self.render[head].fill(Bin::default());
                self.previous.fill(0.);
            }
        }
        if self.age <= PARTS {
            fft.time[..HOP].copy_from_slice(&self.previous);
            fft.time[HOP..].copy_from_slice(samples);
            self.previous = *samples;
            fft.forward()?;
            self.render[head].copy_from_slice(&fft.bins);
        }
        Ok(power)
    }
}

impl Filter {
    pub fn new() -> Self {
        Self {
            paths: std::array::from_fn(|_| Path::new()),
            head: 0,
            power: [0.; BINS],
            smoothed: [0.; 3],
            gain: 1.,
            ticks: 0,
            dominant: 0,
            noise: [0.; BINS],
            trusted: false,
            suspended: false,
            misses: 0,
            quality: 0.,
            render_age: PARTS,
        }
    }

    fn clear_samples(&mut self) {
        for path in &mut self.paths {
            path.render.fill(ZERO);
            path.previous.fill(0.);
            path.age = PARTS + 1;
        }
        self.dominant = 0;
        self.power.fill(0.);
        self.smoothed.fill(0.);
        self.noise.fill(0.);
        self.quality = 0.;
        self.misses = 0;
        self.render_age = PARTS;
    }

    pub fn capture_gap(&mut self) {
        if self.trusted && !self.suspended {
            // Retain a proven impulse response, never queued audio. Require
            // fresh evidence that the old taps still reduce the microphone.
            self.clear_samples();
            for path in &mut self.paths {
                path.shadow.copy_from_slice(&path.foreground);
            }
            self.suspended = true;
        } else {
            self.clear();
        }
    }

    pub fn clear(&mut self) {
        self.clear_samples();
        for path in &mut self.paths {
            path.foreground.fill(ZERO);
            path.shadow.fill(ZERO);
            path.ticks = 0;
            path.variance.fill([0.; BINS]);
        }
        self.trusted = false;
        self.suspended = false;
        self.gain = 1.;
        self.ticks = 0;
    }

    fn predict(&self, fft: &mut Fft, foreground: bool) -> Result<Frame> {
        fft.bins.fill(Bin::default());
        for path in self.paths.iter().filter(|p| p.age <= PARTS) {
            let bank = if foreground {
                &path.foreground
            } else {
                &path.shadow
            };
            for (i, w) in bank.iter().enumerate() {
                let x = &path.render[(i + self.head) % PARTS];
                for ((y, &w), &x) in fft.bins.iter_mut().zip(w).zip(x) {
                    *y += w * x;
                }
            }
        }
        fft.inverse()?;
        Ok(fft.time[HOP..].try_into().unwrap())
    }

    pub fn run(
        &mut self,
        fft: &mut Fft,
        ref_in: &[Frame; 2],
        mic: &Frame,
        align: &super::align::Aligner,
        speech: f32,
    ) -> Result<Frame> {
        self.head = (self.head + PARTS - 1) % PARTS;
        let mid = self.paths[0].push(fft, self.head, &ref_in[0])?;
        let side = self.paths[1].push(fft, self.head, &ref_in[1])?;
        self.dominant = usize::from(side > 2. * mid);
        self.render_age = self.paths[0].age.min(self.paths[1].age);
        if self.render_age > PARTS {
            // The last good fit described the previous playback. Keeping
            // that quality after the tail ends can re-engage a stale tap.
            self.quality = 0.;
            self.power.fill(0.);
            self.smoothed.fill(0.);
            return Ok([0.; HOP]);
        }

        let candidate = self.predict(fft, false)?;
        let mut echo = if self.trusted {
            self.predict(fft, true)?
        } else {
            [0.; HOP]
        };
        let mut powers = [0.; 3];
        fft.time[..HOP].fill(0.);
        for i in 0..HOP {
            let d = mic[i];
            let err = d - candidate[i];
            powers[0] += d * d;
            powers[1] += err * err;
            powers[2] += (d - echo[i]).powi(2);
            fft.time[HOP + i] = err;
        }
        for (avg, value) in self.smoothed.iter_mut().zip(powers) {
            *avg += 0.18 * (value - *avg);
        }
        let [dry, bg, fg] = self.smoothed;
        // Never inject a stale prediction into a quiet or muted microphone.
        let reliable = align.corroborated
            && bg < 0.96 * fg
            && bg < 0.94 * dry
            && dry > 1e-8
            && powers[1] < powers[2]
            && powers[1] < powers[0];
        if reliable {
            for path in &mut self.paths {
                path.foreground.copy_from_slice(&path.shadow);
            }
            self.smoothed[2] = bg;
            self.trusted = true;
            for (i, v) in echo.iter_mut().enumerate() {
                *v += (candidate[i] - *v) * ((i + 1) as f32 / HOP as f32);
            }
        } else if bg > 2. * dry + 1e-5 && fg < dry {
            for path in &mut self.paths {
                path.shadow.copy_from_slice(&path.foreground);
            }
            self.smoothed[1] = fg;
            fft.time[HOP..]
                .iter_mut()
                .zip(mic.iter().zip(&echo))
                .for_each(|(e, (&d, &y))| *e = d - y);
        }
        // Zero microphone energy is no evidence for a stored echo path.
        self.quality = ((dry - self.smoothed[2]) / dry.max(1e-8)).clamp(0., 1.);
        // A disappearing correlation peak by itself is normal during
        // double-talk. Suspend subtraction only when the old path actually
        // makes the microphone prediction worse. Keep both banks intact so
        // speech pauses and the first returning echo do not force a restart.
        if self.quality > 0.1 || powers[2] < 0.92 * powers[0] {
            self.misses = 0;
        } else if powers[2] > 1.03 * powers[0] + 1e-10 {
            self.misses = self.misses.saturating_add(1);
        }
        // A coincidental vowel match after a long speaker mute can
        // otherwise bring back a delayed microphone tap for a few hops.
        let threshold = if self.suspended && !align.corroborated {
            0.30
        } else {
            0.22
        };
        if align.recent()
            || self.quality > threshold
            || (powers[0] > 1e-8 && powers[2] < 0.5 * powers[0])
        {
            self.suspended = false;
        } else if self.misses >= 4 {
            self.suspended = true;
        }
        if self.suspended {
            echo.fill(0.);
        }
        if powers[0] < 1e-12 || !bg.is_finite() {
            if !bg.is_finite() {
                self.clear();
            }
            return Ok([0.; HOP]);
        }
        if self.trusted && !self.suspended {
            // Correct fast changes in device gain without training the
            // room filter on that transient. A low-correlation estimate
            // must never be scaled up to match a local talker.
            let mut norm = 0.;
            let mut dot = 0.;
            for (&d, &y) in mic.iter().zip(&echo) {
                norm += y * y;
                dot += d * y;
            }
            let correlation = dot / (norm * powers[0] + 1e-14).sqrt();
            let scale = (dot / (norm + 1e-12)).clamp(0.25, 4.);
            let weight = ((correlation - 0.68) / 0.24).clamp(0., 1.);
            let adjust = (((scale - 1.).abs() - 0.08) * 5.).clamp(0., 1.) * weight;
            let gain = 1. + adjust * (scale - 1.);
            if norm * gain * gain - 2. * dot * gain > 0.4 * powers[0] {
                echo.fill(0.);
            } else {
                for sample in &mut echo {
                    *sample *= gain;
                }
            }
        }

        // A rapidly changing measured delay makes a stationary filter too
        // confident. Increase process noise during motion. In steady rooms
        // let the covariance shrink so a local speaker cannot train the taps.
        let motion = align.motion;
        // A likely local speaker slows the shadow update without stopping
        // adaptation during a change in the echo path.
        let adapt = 1. - 0.85 * speech * (1. - motion);
        let drift = 0.001 + 0.009 * motion;
        let floor = 0.001 + 0.007 * motion;
        // The aligned direct path is in the first partition. Keep a small
        // nonzero prior for late reflections in the 160 ms impulse response.
        let prior: [f32; PARTS] = std::array::from_fn(|i| 1. / (1. + i as f32).powi(2) + 0.01);
        let rendered = mid + side;
        if rendered > 1e-5 {
            let gain = (powers[0] / rendered).clamp(0.01, 400.);
            let rate = if self.ticks <= 8 {
                0.25
            } else if gain < self.gain {
                0.08
            } else {
                0.01
            };
            self.gain += rate * adapt * (gain - self.gain);
        }
        let mut den = [0.; BINS];
        // A single microphone observes the sum of both paths. Share
        // its innovation denominator so correlated stereo sources cannot
        // each learn the full microphone error.
        for path in self.paths.iter_mut().filter(|p| p.age <= PARTS) {
            for (i, p) in path.variance.iter_mut().enumerate() {
                let initial = prior[i] * self.gain.max(0.08);
                let refspec = &path.render[(i + self.head) % PARTS];
                for k in 0..BINS {
                    let process = path.shadow[i][k].norm_sqr();
                    p[k] = if path.ticks < 6 {
                        initial
                    } else {
                        ((1. - drift) * p[k] + drift * process).max(initial * floor)
                    };
                    den[k] += refspec[k].norm_sqr() * p[k];
                }
            }
            path.ticks = path.ticks.saturating_add(1);
        }
        self.ticks = self.ticks.saturating_add(1);
        fft.forward()?;
        let mut inv = [0.; BINS];
        let step: Spectrum = std::array::from_fn(|k| {
            let err = fft.bins[k];
            let instant = err.norm_sqr();
            self.noise[k] += 0.12 * (instant - self.noise[k]);
            self.power[k] += 0.15 * (den[k] - self.power[k]);
            // The innovation includes uncorrelated near-end speech. Both
            // instantaneous and smoothed error powers limit the update.
            inv[k] = 1.10 * adapt
                / (den[k]
                    + 0.12 * self.power[k]
                    + 0.55 * (instant + 0.35 * self.noise[k])
                    + 0.000001);
            err * inv[k]
        });
        for path in self.paths.iter_mut().filter(|p| p.age <= PARTS) {
            for (i, w) in path.shadow.iter_mut().enumerate() {
                let x = &path.render[(i + self.head) % PARTS];
                let p = &mut path.variance[i];
                for k in 0..BINS {
                    fft.bins[k] = x[k].conj() * step[k] * p[k];
                    // Only half of each overlap-save FFT is independent.
                    p[k] *= (1. - 0.5 * inv[k] * p[k] * x[k].norm_sqr()).max(0.1);
                }
                fft.inverse()?;
                // Only the causal half of the partition can be retained.
                fft.time[HOP..].fill(0.);
                fft.forward()?;
                for (tap, &grad) in w.iter_mut().zip(fft.bins.iter()) {
                    *tap += grad;
                }
            }
        }
        Ok(echo)
    }
}
