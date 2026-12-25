//! Adjust DPDFNet's output level using time-aligned evidence of local speech.
//! This operates on the surviving spectrum only. No path mixes removed echo
//! or unfiltered microphone audio back into the denoiser output.
use super::{
    BINS, HOP, Spectrum, Speech,
    mask::{WIDTH, decode, linear, log_power, sigmoid},
};
use crate::dsp::dpdfnet::DELAY_HOPS;
use realfft::num_complex::Complex32 as Bin;

// The final hop of DPDFNet's delay belongs to overlap-add. All context is
// drawn from the remaining delay, shortened when playback arrives late.
const CONTEXT: usize = DELAY_HOPS - 1;
const INPUT: usize = 25;
const WORDS: usize = (INPUT + 1) * 32 + 33 * 16 + 17 * 3;
const BYTES: usize = 4 * WORDS;
const WEIGHTS: &[u8; BYTES] = include_bytes!("recovery.f32");

#[derive(Clone)]
struct Analysis {
    spectrum: Spectrum,
    speech: Option<Speech>,
    power: f32,
    level: f32,
    mic: f32,
    voiced: f32,
}

impl Analysis {
    fn new(spectrum: Spectrum, speech: Option<Speech>, mic: f32) -> Self {
        let mut power = 0.;
        let mut voiced = 0.;
        let mut k = 0;
        for (b, width) in WIDTH.into_iter().enumerate() {
            let part = spectrum[k..k + width]
                .iter()
                .map(|x| x.norm_sqr())
                .sum::<f32>();
            power += part;
            if let Some(hint) = &speech {
                voiced += part * hint.gains[b];
            }
            k += width;
        }
        Self {
            spectrum,
            speech,
            power,
            level: log_power(power / HOP as f32),
            mic: log_power(mic * HOP as f32),
            voiced: voiced / (power + 1e-9),
        }
    }

    fn context(&self) -> [f32; 4] {
        let (p, q) = self
            .speech
            .as_ref()
            .map_or((0., 0.), |s| (s.probability, s.quality));
        [p, q, self.voiced, self.level]
    }

    // Projection onto the surviving spectrum and its agreement with the
    // AEC output. As in the primary mask, exclude the Nyquist bin.
    fn compare(&self, hint: &Speech, wet: &[f32; BINS * 2]) -> [f32; 4] {
        let mut power = 0.;
        let mut dot = 0.;
        let mut weighted = 0.;
        let mut k = 0;
        let post = wet.as_chunks::<2>().0;
        for (b, width) in WIDTH.into_iter().enumerate() {
            let mut part = 0.;
            for (x, &[re, im]) in self.spectrum[k..k + width].iter().zip(&post[k..]) {
                part += re * re + im * im;
                dot += x.re * re + x.im * im;
            }
            weighted += part * hint.gains[b];
            power += part;
            k += width;
        }
        [
            log_power(power / HOP as f32),
            dot / (self.power * power + 1e-14).sqrt(),
            (dot / (power + 1e-6)).clamp(0., 4.),
            weighted / (power + 1e-9),
        ]
    }
}

#[derive(Clone)]
pub(crate) struct Recovery {
    weights: Box<[f32]>,
    history: Box<[Analysis]>,
    head: usize,
    mean: [f32; 7],
    recent: [[f32; 2]; 3],
}

impl Recovery {
    pub fn new() -> Self {
        Self {
            weights: decode(WEIGHTS).into_boxed_slice(),
            history: vec![Analysis::new([Bin::default(); BINS], None, 0.); CONTEXT + 1]
                .into_boxed_slice(),
            head: 0,
            mean: [0.; 7],
            recent: [[0.; 2]; 3],
        }
    }

    pub fn reset(&mut self) {
        for past in &mut self.history {
            past.speech = None;
        }
        self.head = 0;
        self.recent.fill([0.; 2]);
        self.mean.fill(0.);
    }

    #[cfg(test)]
    pub(crate) fn set_test_weights(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        anyhow::ensure!(bytes.len() == BYTES, "Wrong recovery checkpoint size");
        let values = decode(bytes);
        anyhow::ensure!(
            values.iter().all(|v| v.is_finite()),
            "Invalid recovery checkpoint"
        );
        self.weights = values.into_boxed_slice();
        self.reset();
        Ok(())
    }

    pub fn push(&mut self, input: Spectrum, speech: Option<Speech>, mic: f32) {
        self.history[self.head] = Analysis::new(input, speech, mic);
        self.head = (self.head + 1) % self.history.len();
    }

    fn predict(&self, x: &[f32; INPUT]) -> [f32; 3] {
        let w = &self.weights;
        let h = linear::<32>(x, &w[..800], &w[800..832]).map(|v| v.max(0.));
        let h = linear::<16>(&h, &w[832..1344], &w[1344..1360]).map(|v| v.max(0.));
        linear::<3>(&h, &w[1360..1408], &w[1408..])
    }

    fn smooth(&mut self, level: [f32; 2]) -> [f32; 2] {
        let [a, b, c] = self.recent;
        self.recent = [level, a, b];
        std::array::from_fn(|i| 0.50 * level[i] + 0.28 * a[i] + 0.15 * b[i] + 0.07 * c[i])
    }

    pub fn apply(&mut self, advance: usize, wet: &mut [f32; BINS * 2]) -> f32 {
        debug_assert!(advance <= CONTEXT);
        let at =
            |i: usize| &self.history[(self.head + (advance + i).min(CONTEXT)) % self.history.len()];
        let past = at(0);
        let Some(hint) = &past.speech else {
            for m in &mut self.mean {
                *m *= 0.85;
            }
            self.smooth([0.; 2]);
            return 1.;
        };
        // At the end of committed history repeat the last reliable estimate.
        let mut peak = 0.0f32;
        let mut future = [0.; 4];
        for i in 1..=CONTEXT {
            let f = at(i).context();
            peak = peak.max(f[0]);
            for j in 0..4 {
                future[j] += f[j] / CONTEXT as f32;
            }
        }
        let [next, quality, voiced, level] = future;
        let [y, corr, projection, band] = past.compare(hint, wet);
        let p = hint.probability;
        let x = past.level;
        let delta = y - x;
        let features = [p, delta, corr, band, projection * 0.5, x, y];
        for (m, z) in self.mean.iter_mut().zip(features) {
            *m = 0.85 * *m + 0.15 * z;
        }
        let [
            activity,
            change,
            similarity,
            salience,
            average_lift,
            pre,
            post,
        ] = self.mean;
        // Kept in the same order as scripts/aec/train_levels.py::inputs.
        let [gain, attenuation, restore] = self.predict(&[
            p,
            next,
            activity,
            peak,
            hint.quality,
            x,
            y,
            delta,
            corr,
            projection * 0.5,
            band,
            voiced,
            past.voiced,
            past.mic - x,
            change,
            similarity,
            salience,
            average_lift,
            p - activity,
            x - pre,
            y - post,
            next - p,
            quality - hint.quality,
            level - x,
            (CONTEXT - advance) as f32 / CONTEXT as f32,
        ]);

        let clip = |v: f32| v.clamp(0., 1.);
        let voice = clip(0.55 * p + 0.30 * next + 0.15 * activity);
        let likely = clip(2.15 * voice - 0.22);
        let strong = clip(3.4 * voice - 1.65);
        let agreement = clip(2. * corr - 0.5);
        let need = ((projection - 1.).clamp(0., 1.5) + 0.36).min(1.7);
        let lift = need * likely * (0.15 + 0.85 * agreement) * sigmoid(gain);
        let cut = 0.73 * sigmoid(attenuation - 2.9);
        let safe = strong * agreement * sigmoid(restore - 2.);
        let [net, boost] = self.smooth([lift - cut, safe]);

        // Log powers are scaled by 1/4. Bound the rise both absolutely
        // and relative to the input level, even after smoothing.
        let inverse = 10.0f32.powf((-2. * delta).clamp(-8., 2.));
        let missing = (inverse * corr - 2.3).clamp(0., 7.);
        let bound = (1.15 * inverse).clamp(1., 4.);
        let multiplier = (1. + net + missing * boost).min(bound);
        for v in wet {
            *v *= multiplier;
        }
        multiplier
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::digest::{SHA256, digest};

    fn frame(t: usize) -> Spectrum {
        std::array::from_fn(|k| {
            let re = ((17 * k + 13 * t) % 59) as f32 - 20.;
            let im = ((19 * k + 31 * t) % 53) as f32 - 27.;
            Bin::new(re / 32., im / 64.) / (k + 1) as f32
        })
    }

    fn push(net: &mut Recovery, t: usize) {
        let speech = (!matches!(t, 8 | 9)).then(|| Speech {
            probability: (t % 7) as f32 / 6.,
            quality: 0.6,
            gains: std::array::from_fn(|b| ((b + t) % 16) as f32 / 16.),
        });
        net.push(frame(t), speech, 1e-5 * (1 + t) as f32);
    }

    #[test]
    fn level_model_matches_pytorch_with_varying_context() {
        // Generated with scripts/aec/checkpoint.py --recovery.
        let expected = [
            [0.53305966, 1.0, 2.0385427, 1.0070267, 0.82139444],
            [0.74027306, 1.0, 2.334587, 0.95466083, 0.837871],
            [0.59523267, 1.0, 1.835943, 1.4030766, 0.86215985],
        ];
        let mut net = Recovery::new();
        for (budget, reference) in [CONTEXT, 2, 0].into_iter().zip(expected) {
            net.reset();
            for t in 0..budget {
                push(&mut net, t);
            }
            for t in 0..20 {
                push(&mut net, t + budget);
                let mut wet = [0.; BINS * 2];
                for (out, x) in wet.as_chunks_mut::<2>().0.iter_mut().zip(frame(t)) {
                    let y = (x * 0.075 + x.conj() * 0.02) * (1 + t % 8) as f32;
                    *out = [y.re, y.im];
                }
                let original = wet;
                let gain = net.apply(CONTEXT - budget, &mut wet);
                if matches!(t, 8 | 9) {
                    assert_eq!(wet, original);
                }
                if let Some(i) = [4, 8, 11, 16, 19].iter().position(|&s| t == s) {
                    assert!(
                        (gain - reference[i]).abs() < 3e-5,
                        "budget {budget} t={t} gain={gain} want={}",
                        reference[i]
                    );
                }
            }
        }
    }

    #[test]
    fn recovery_checks_packed_parameters() {
        const EXPECTED: [u8; 32] = [
            0x4a, 0xb3, 0xd9, 0xe6, 0x03, 0xa5, 0x5c, 0xfa, 0x19, 0x1c, 0xac, 0xb1, 0xf9, 0x34,
            0x15, 0x14, 0x9e, 0x15, 0x28, 0x3a, 0xfe, 0xbd, 0x22, 0x0e, 0xae, 0x44, 0xf0, 0x9d,
            0x59, 0xba, 0xa5, 0x72,
        ];
        assert_eq!(digest(&SHA256, WEIGHTS).as_ref(), EXPECTED);
        let mut net = Recovery::new();
        net.set_test_weights(WEIGHTS).unwrap();
        assert!(net.set_test_weights(&WEIGHTS[4..]).is_err());
        let mut invalid = *WEIGHTS;
        invalid[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(net.set_test_weights(&invalid).is_err());
    }

    #[test]
    fn recovery_enforces_both_level_limits_after_smoothing() {
        let mut net = Recovery::new();
        net.set_test_weights(&[0; BYTES]).unwrap();
        let speech = Speech {
            probability: 1.,
            quality: 1.,
            gains: [1.; 48],
        };
        for level in [0.001, 0.01, 0.3, 1., 3., 25.] {
            net.push([Bin::new(1., 0.); BINS], Some(speech), 0.1);
            let mut wet = std::array::from_fn(|i| if i % 2 == 0 { level } else { 0. });
            let gain = net.apply(CONTEXT, &mut wet);
            assert!((0.2699..=4.0).contains(&gain));
            assert!(wet[0] <= (1.1501f32).max(level));
        }
        net.reset();
        let mut wet = [0.5; BINS * 2];
        assert_eq!(net.apply(0, &mut wet), 1.);
        assert_eq!(wet, [0.5; BINS * 2]);
    }
}
