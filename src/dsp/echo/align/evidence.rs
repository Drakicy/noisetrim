//! Reject coincidences between two people's speech before changing delay.
//! GCC-PHAT proposes a lag. Check for the same event in the microphone
//! and the loopback. Require support on independent audio.

use super::{HISTORY, HOP, PhaseCheck, RANGE, WINDOW};

#[derive(Default, Copy, Clone)]
pub(super) struct Evidence {
    // Sign of the normalized correlation on the first and last 80 ms.
    // Zero denotes an unsupported half. Inverted paths are valid too.
    first: i8,
    last: i8,
    distinct: bool,
    coherent: bool,
    prominent: bool,
    sharp: bool,
    verified: bool,
}

impl Evidence {
    pub fn measure(
        mic: &[f32],
        render: &[f32],
        write: usize,
        lag: usize,
        prominence: f32,
        quality: f32,
        initial: Option<&mut PhaseCheck>,
    ) -> anyhow::Result<Self> {
        let mut result = Self::default();
        let mut best = 0.;
        // The whitening in PHAT can move the peak by a few samples.
        for delta in -4..=4 {
            let at = lag.saturating_add_signed(delta);
            let mut j = (write + 2 * HISTORY - WINDOW - at) % HISTORY;
            let mut parts = [(0f32, 0f32, 0f32); 4];
            let mut px = mic[0];
            let mut py = render[j];
            for (i, &sample) in mic.iter().enumerate().skip(1) {
                j += 1;
                if j == HISTORY {
                    j = 0;
                }
                let v = render[j];
                // Pre-emphasis reduces spurious matches of pitched vowels.
                let a = sample - 0.98 * px;
                let b = v - 0.98 * py;
                let z = &mut parts[i / (WINDOW / 4)];
                z.0 += a * a;
                z.1 += b * b;
                z.2 += a * b;
                px = sample;
                py = v;
            }
            let (x, y, d) = parts
                .iter()
                .fold((0., 0., 0.), |(x, y, d), c| (x + c.0, y + c.1, d + c.2));
            let corr = d / (x * y + 1e-14).sqrt();
            let strength = corr.abs();
            let distinct = strength > 0.09 && (prominence > 1.3 || strength > 0.35);
            let coherent = strength > 0.18;
            if strength <= best || !(distinct || coherent) {
                continue;
            }
            best = strength;
            // Accept a single 40 ms section in each half so that a pause
            // between syllables doesn't obscure the supporting audio.
            let sign = |p: &[(f32, f32, f32)]| {
                if p.iter()
                    .any(|z| z.2 * corr.signum() > 0.075 * (z.0 * z.1 + 1e-14).sqrt())
                {
                    corr.signum() as i8
                } else {
                    0
                }
            };
            result = Self {
                first: sign(&parts[..2]),
                last: sign(&parts[2..]),
                distinct,
                coherent,
                prominent: prominence > 2.,
                sharp: quality > 1.6 && strength > 0.38,
                verified: false,
            };
        }
        // On startup only, check strong peaks in the frequency domain.
        // Later path changes always need repeated delay observations.
        if let Some(check) = initial
            && quality > 0.5
            && prominence > 1.2
            && best > 0.125
            && result.first != 0
            && result.last != 0
        {
            result.verified = check.matches(mic, render, write, lag)?;
        }
        Ok(result)
    }
}

#[derive(Copy, Clone)]
struct Peak {
    lag: f32,
    age: usize,
    evidence: Evidence,
}

impl Peak {
    fn agrees(&self, lag: f32, later: Evidence) -> bool {
        let prior = self.evidence;
        // Follow modest movement when both peaks have strong waveform
        // support. A weak peak can also be a vowel from the same talker
        // on headphones. Require agreement within 0.1 ms, or wait for
        // a third observation in Candidates::confirm.
        let limit = if prior.coherent && later.coherent {
            24.
        } else {
            0.01 * HOP as f32
        };
        let tolerance = (3. + 0.35 * self.age as f32).min(limit);
        if prior.first != later.last || later.last == 0 || (self.lag - lag).abs() > tolerance {
            return false;
        }
        // Uncertain peaks need two complete, non-overlapping windows.
        // On very clear paths we can use the disjoint halves earlier.
        prior.distinct
            && later.distinct
            && (self.age >= 16
                || self.age >= 8 && prior.prominent && later.prominent
                || prior.sharp && later.sharp)
            || prior.coherent && later.coherent && self.age >= 16
    }
}

#[derive(Default)]
pub(super) struct Candidates([Option<Peak>; 6]);

impl Candidates {
    pub fn tick(&mut self) {
        for item in &mut self.0 {
            if let Some(p) = item {
                p.age += 1;
                if p.age > 72 {
                    *item = None;
                }
            }
        }
    }

    pub fn pending(&self) -> bool {
        self.0[0].is_some()
    }

    pub fn stay(&self, scan: usize) -> bool {
        self.0[0].is_some_and(|p| p.age < 19 && (p.lag >= RANGE as f32) == (scan != 0))
    }

    pub fn confirm(&mut self, lag: f32, evidence: Evidence) -> bool {
        if evidence.verified {
            return true;
        }
        if evidence.last != 0 {
            // Moving devices and competing reflections can swap the
            // dominant peak. Require three observations at least 120 ms
            // apart if the path is only stable to within 4 ms.
            let mut age = 0;
            let mut count = 0;
            for p in self.0.iter().flatten() {
                if p.agrees(lag, evidence) {
                    return true;
                }
                if p.age >= age + 12 && (p.lag - lag).abs() <= 0.4 * HOP as f32 {
                    age = p.age;
                    count += 1;
                    if count == 2 {
                        return true;
                    }
                }
            }
        }
        if evidence.first != 0 {
            self.0.rotate_right(1);
            self.0[0] = Some(Peak {
                lag,
                age: 0,
                evidence,
            });
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tick(c: &mut Candidates, n: usize) {
        for _ in 0..n {
            c.tick();
        }
    }

    #[test]
    fn ambiguous_peaks_need_independent_evidence() {
        let mut c = Candidates::default();
        let p = Evidence {
            first: -1,
            last: -1,
            distinct: true,
            ..Evidence::default()
        };
        assert!(!c.confirm(100., p));
        tick(&mut c, 8);
        assert!(!c.confirm(100., p));
        tick(&mut c, 8);
        assert!(!c.confirm(
            100.,
            Evidence {
                first: 0,
                last: 1,
                ..p
            }
        ));
        assert!(!c.confirm(
            100.,
            Evidence {
                first: 0,
                last: 0,
                ..p
            }
        ));
        assert!(c.confirm(100., p));
        tick(&mut c, 73);
        assert!(!c.pending());
        assert!(!c.confirm(100., p));
    }

    #[test]
    fn one_weak_vowel_match_cannot_explain_a_moving_echo() {
        let strong = Evidence {
            first: 1,
            last: 1,
            distinct: true,
            coherent: true,
            ..Evidence::default()
        };
        let weak = Evidence {
            coherent: false,
            ..strong
        };
        // Observed with disjoint sentences from a single VCTK talker
        // (headphone_stress.py, same 91, 50 ms packet delivery).
        let initial = 47_601.41;
        let later = 47_611.93;
        for (a, b) in [(weak, strong), (strong, weak), (weak, weak)] {
            let mut candidates = Candidates::default();
            assert!(!candidates.confirm(initial, a));
            tick(&mut candidates, 32);
            assert!(!candidates.confirm(later, b));
            tick(&mut candidates, 16);
            assert!(candidates.confirm(later + 8., b));
        }
        let mut candidates = Candidates::default();
        assert!(!candidates.confirm(initial, strong));
        tick(&mut candidates, 32);
        assert!(candidates.confirm(later, strong));
    }

    #[test]
    fn switching_peaks_need_three_observations_spaced_in_time() {
        let mut c = Candidates::default();
        let p = Evidence {
            first: 1,
            last: 1,
            coherent: true,
            ..Evidence::default()
        };
        assert!(!c.confirm(100., p));
        tick(&mut c, 12);
        assert!(!c.confirm(200., p));
        tick(&mut c, 8);
        assert!(!c.confirm(270., p));
        tick(&mut c, 4);
        assert!(!c.confirm(380., p));
        assert!(c.confirm(270., p));
    }
}
