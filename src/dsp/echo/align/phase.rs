//! A cold start can be audible for the duration of a second lag search.
//! Check whether one strong candidate already has independent support.
//! The transfer phase of a stationary loudspeaker path should repeat
//! across disjoint speech segments, even on a polarity-inverted path.

use super::{Fft, HISTORY, HOP, WINDOW};
use anyhow::Result;
use realfft::num_complex::Complex32;

const BLOCK: usize = 2 * HOP; // 20 ms, 50 Hz bins
const FRAMES: usize = WINDOW / BLOCK;
const FIRST: usize = 4;
const BINS: usize = 241 - FIRST; // 200 Hz through 12 kHz
const _: () = assert!(WINDOW == BLOCK * FRAMES && FRAMES.is_multiple_of(2));

pub(super) struct PhaseCheck {
    fft: Fft,
    hann: Box<[f32]>,
    cross: Box<[[Complex32; BINS]]>,
}

impl PhaseCheck {
    pub fn new() -> Self {
        Self {
            fft: Fft::new(BLOCK),
            hann: (0..BLOCK)
                .map(|i| {
                    (i as f32 * std::f32::consts::PI / BLOCK as f32)
                        .sin()
                        .powi(2)
                })
                .collect(),
            cross: vec![[Complex32::default(); BINS]; FRAMES].into_boxed_slice(),
        }
    }

    pub fn matches(
        &mut self,
        mic: &[f32],
        render: &[f32],
        write: usize,
        lag: usize,
    ) -> Result<bool> {
        let mut j = (write + 2 * HISTORY - WINDOW - lag) % HISTORY;
        let mut levels = [0.; FRAMES];
        let mut peak = 0.0f32;
        for (frame, cross) in self.cross.iter_mut().enumerate() {
            for i in 0..BLOCK {
                self.fft.time[i] = self.hann[i] * mic[frame * BLOCK + i];
            }
            self.fft.forward()?;
            cross.copy_from_slice(&self.fft.bins[FIRST..FIRST + BINS]);
            for i in 0..BLOCK {
                self.fft.time[i] = self.hann[i] * render[j];
                j += 1;
                if j == HISTORY {
                    j = 0;
                }
            }
            self.fft.forward()?;
            let mut max = 0.0f32;
            for (p, r) in cross.iter_mut().zip(&self.fft.bins[FIRST..]) {
                *p *= r.conj();
                max = max.max(p.norm_sqr());
            }
            levels[frame] = max.sqrt();
            peak = peak.max(levels[frame]);
        }

        // Sum the phase vectors separately in each 80 ms half. The
        // relative floors give very quiet frames and bins less weight.
        let mut dot = 0.;
        let mut sums = 0.;
        let mut powers = 0.;
        for k in 0..BINS {
            let mut phase = [Complex32::default(); 2];
            let mut energy = [0.; 2];
            for (i, frame) in self.cross.iter().enumerate() {
                let p = frame[k];
                let v = p / (p.norm() + 0.001 * levels[i] + 1e-6 * peak + 1e-12);
                let half = i / (FRAMES / 2);
                phase[half] += v;
                energy[half] += v.norm_sqr();
            }
            let [a, b] = phase;
            dot += a.re * b.re + a.im * b.im;
            sums += a.norm_sqr() * b.norm_sqr();
            powers += energy[0] * energy[1];
        }
        // The first test requires repeatability across time. The second
        // requires support over many frequencies. One sustained tone
        // cannot pass merely by having the same pitch in both signals.
        Ok(dot > 10. * (powers + 1e-10).sqrt() && dot > 4. * (sums + 1e-10).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_phase_needs_two_segments_and_broadband_support() -> Result<()> {
        let mut test = PhaseCheck::new();
        let write = HOP;
        let lag = 97;
        let mut seed = 0x37a4_fc25_u32;
        let render: Vec<_> = (0..HISTORY)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as i32 as f32 * 1.0e-10
            })
            .collect();
        let start = write + HISTORY - WINDOW - lag;
        let mut mic: Vec<_> = (0..WINDOW)
            .map(|i| -0.5 * render[(start + i) % HISTORY])
            .collect();
        assert!(test.matches(&mic, &render, write, lag)?);
        assert!(!test.matches(&mic, &render, write, lag + 2000)?);
        mic[WINDOW / 2..].fill(0.);
        assert!(!test.matches(&mic, &render, write, lag)?);
        mic.fill(0.);
        assert!(!test.matches(&mic, &render, write, lag)?);

        let sine: Vec<_> = (0..HISTORY)
            .map(|i| (std::f32::consts::TAU * (i % 48) as f32 / 48.).sin())
            .collect();
        assert!(!test.matches(&sine[..WINDOW], &sine, WINDOW, 0)?);
        Ok(())
    }
}
