//! Causal frequency-aware GRU with a local speech activity head and a
//! residual echo mask. The packed matrices are input-major for SIMD.
use super::{HOP, Spectrum};
#[cfg(any(test, noisetrim_external_models))]
use anyhow::Context;
use anyhow::{Result, ensure};
const BANDS: usize = 48;
const STATE: usize = 128;
const INPUT: usize = 24;
const EMBED: usize = 8;
const LOCAL: usize = INPUT + 3 * EMBED + 1;
const HIDDEN: usize = 32;
const ENCODED: usize = EMBED * BANDS;
const GATES: usize = 3 * STATE;
const WORDS: usize = 248874;
const BYTES: usize = WORDS * 4;
pub(super) const WIDTH: [usize; BANDS] = {
    let mut w = [0; BANDS];
    let mut i = 0;
    while i < BANDS {
        w[i] = match i {
            0..=15 => 2,
            16..=27 => 4,
            28..=35 => 8,
            36..=41 => 16,
            _ => 40,
        };
        i += 1;
    }
    w
};
pub(super) const CENTER: [f32; BANDS] = {
    let mut centers = [0.; BANDS];
    let mut bin = 0;
    let mut i = 0;
    while i < BANDS {
        centers[i] = bin as f32 + (WIDTH[i] - 1) as f32 / 2.;
        bin += WIDTH[i];
        i += 1;
    }
    assert!(bin == HOP);
    centers
};

#[cfg(any(test, noisetrim_external_models))]
pub(super) fn read_packaged_weights(mut reader: impl std::io::Read) -> Result<Vec<u8>> {
    use ring::digest::{SHA256, digest};
    const EXPECTED_DIGEST: [u8; 32] = [
        0x4b, 0x0f, 0xd5, 0xf6, 0xc4, 0xb8, 0xd0, 0xb8, 0x9b, 0x89, 0x63, 0x87, 0xd2, 0x8a, 0x3f,
        0x9e, 0x94, 0x87, 0xd4, 0xcc, 0x04, 0xfa, 0xba, 0xd2, 0x3a, 0x81, 0x3e, 0xd3, 0xb0, 0xb3,
        0xb3, 0xdb,
    ];
    let mut bytes = vec![0; BYTES];
    reader.read_exact(&mut bytes).context("Read echo model")?;
    ensure!(reader.read(&mut [0])? == 0, "Invalid echo model length");
    ensure!(
        digest(&SHA256, &bytes).as_ref() == EXPECTED_DIGEST,
        "Echo model does not match this build"
    );
    Ok(bytes)
}

fn load() -> Result<Vec<f32>> {
    // 1.3.x updaters copy this exact ZIP member. Its contents are the new
    // model, verified against this build, regardless of the legacy name.
    #[cfg(noisetrim_external_models)]
    let bytes = read_packaged_weights(super::super::open_model_resource("localvqe-weights.f32")?)?;
    #[cfg(not(noisetrim_external_models))]
    let bytes: &[u8; BYTES] = include_bytes!("weights.f32");
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn linear<const O: usize>(x: &[f32], weights: &[f32], bias: &[f32]) -> [f32; O] {
    debug_assert_eq!(weights.len(), x.len() * O);
    let mut output: [f32; O] = bias.try_into().unwrap();
    for (&input, row) in x.iter().zip(weights.as_chunks::<O>().0) {
        for (sum, &w) in output.iter_mut().zip(row) {
            *sum += input * w;
        }
    }
    output
}

fn sigmoid(z: f32) -> f32 {
    1. / (1. + (-z).exp())
}

#[derive(Default, Clone, Copy)]
struct History {
    envelope: [f32; 4],
    smooth: [f32; 4],
    slow: [f32; 3],
    fast: [f32; 2],
}

fn log_power(power: f32) -> f32 {
    0.25 * (power + 1e-10).log10()
}

pub(super) struct Mask {
    weights: Vec<f32>,
    state: [f32; STATE],
    history: [History; BANDS],
    cross: Box<[[super::Complex32; 3]]>,
    pub activity: f32,
}

impl Mask {
    pub fn new() -> Result<Self> {
        let weights = load()?;
        ensure!(weights.len() == WORDS, "Invalid echo model");
        Ok(Self {
            weights,
            state: [0.; STATE],
            history: [History::default(); BANDS],
            cross: vec![[super::Complex32::default(); 3]; HOP].into_boxed_slice(),
            activity: 0.,
        })
    }
    pub fn reset(&mut self) {
        self.state.fill(0.);
        self.history.fill(History::default());
        self.cross.fill([super::Complex32::default(); 3]);
        self.activity = 0.;
    }
    pub fn predict(
        &mut self,
        render: &Spectrum,
        echo: &Spectrum,
        residual: &Spectrum,
    ) -> [f32; BANDS] {
        let mut words = self.weights.as_slice();
        let mut take = |n| {
            let (a, b) = words.split_at(n);
            words = b;
            a
        };
        let enc = take(INPUT * EMBED);
        let enc_bias = take(EMBED);
        let wi = take(ENCODED * GATES);
        let wh = take(STATE * GATES);
        let bi = take(GATES);
        let bh = take(GATES);
        let project = take(STATE * ENCODED);
        let project_bias = take(ENCODED);
        let local_weights = take(LOCAL * HIDDEN);
        let local_bias = take(HIDDEN);
        let head = take(HIDDEN);
        let head_bias = take(1);
        let vad = take(STATE);
        let vad_bias = take(1);
        debug_assert!(words.is_empty());
        // One zero band of padding on either side.
        let mut encoded = [0.; ENCODED + 2 * EMBED];
        let mut features = [[0.; LOCAL]; BANDS];
        let mut k = 0;
        let mut total = [0.; 4];
        for (j, f) in features.iter_mut().enumerate() {
            let mut powers = [0.; 4];
            let mut cross = 0.;
            let mut coherence = super::Complex32::default();
            let mut correlated = [0.; 3];
            for _ in 0..WIDTH[j] {
                let y = echo[k];
                let e = residual[k];
                powers[0] += render[k].norm_sqr();
                powers[1] += y.norm_sqr();
                powers[2] += e.norm_sqr();
                powers[3] += (y + e).norm_sqr();
                cross += y.re * e.re + y.im * e.im;
                let xm = render[k].conj() * (y + e);
                coherence += xm;
                // Smooth the complex cross spectrum over time, before
                // pooling magnitudes across bins with different phases.
                let pairs = [xm, render[k].conj() * e, y.conj() * e];
                for ((avg, current), sum) in
                    self.cross[k].iter_mut().zip(pairs).zip(&mut correlated)
                {
                    *avg = *avg * 0.92 + current * 0.08;
                    *sum += avg.norm();
                }
                k += 1;
            }
            let w = WIDTH[j] as f32;
            for ((dst, p), sum) in f.iter_mut().zip(powers).zip(&mut total) {
                *dst = log_power(p / w);
                *sum += p;
            }
            f[4] = f[2] - f[1];
            f[5] = f[2] - f[0];
            f[6] = f[3] - f[2];
            f[7] = cross / (powers[1] * powers[2] + w * w * 1e-15).sqrt();
            f[8] = CENTER[j] / HOP as f32;
            f[9] = coherence.norm() / (powers[0] * powers[3] + w * w * 1e-15).sqrt();
            let state = &mut self.history[j];
            let history = &mut state.envelope;
            history[3] = (0.8 * history[3]).max(powers[0] / w);
            for (p, &new) in history[..3].iter_mut().zip(&powers) {
                *p = 0.94 * *p + 0.06 * new / w;
            }
            let [x, y, e, peak] = history.map(log_power);
            f[10] = peak;
            f[11] = y - x;
            f[12] = e - y;
            f[13] = f[3] - peak;
            for (p, value) in state.smooth.iter_mut().zip(powers) {
                *p = 0.92 * *p + 0.08 * value;
            }
            let [x, y, e, m] = state.smooth;
            let floor = w * w * 1e-15;
            f[14] = correlated[0] / (x * m + floor).sqrt();
            f[15] = correlated[1] / (x * e + floor).sqrt();
            f[16] = correlated[2] / (y * e + floor).sqrt();
            for (p, i) in state.slow.iter_mut().zip([0, 2, 3]) {
                *p = 0.986 * *p + 0.014 * powers[i] / w;
            }
            for (p, i) in state.fast.iter_mut().zip([3, 0]) {
                *p = 0.88 * *p + 0.12 * powers[i] / w;
            }
            let [x, e, m] = state.slow.map(log_power);
            f[20] = f[3] - f[0] - (m - x);
            f[21] = f[2] - peak - (e - x);
            f[22] = f[3] - log_power(state.fast[0]);
            f[23] = f[0] - log_power(state.fast[1]);
        }
        let wide = total.map(|p| log_power(p / HOP as f32));
        for (j, f) in features.iter_mut().enumerate() {
            f[17] = f[0] - wide[0];
            f[18] = f[3] - wide[3];
            f[19] = f[2] - wide[2];
            let embedding = linear::<EMBED>(&f[..INPUT], enc, enc_bias);
            encoded[EMBED * (j + 1)..EMBED * (j + 2)]
                .copy_from_slice(&embedding.map(|v| v.max(0.)));
        }
        let a = linear::<GATES>(&encoded[EMBED..EMBED + ENCODED], wi, bi);
        let b = linear::<GATES>(&self.state, wh, bh);
        for (i, s) in self.state.iter_mut().enumerate() {
            let r = sigmoid(a[i] + b[i]);
            let z = sigmoid(a[STATE + i] + b[STATE + i]);
            let n = (a[2 * STATE + i] + r * b[2 * STATE + i]).tanh();
            *s = n + z * (*s - n);
        }
        self.activity = sigmoid(linear::<1>(&self.state, vad, vad_bias)[0]);
        let context = linear::<ENCODED>(&self.state, project, project_bias);
        std::array::from_fn(|j| {
            let f = &mut features[j];
            let (local, _) = f[INPUT..].as_chunks_mut::<EMBED>();
            local[0].copy_from_slice(&context[EMBED * j..EMBED * (j + 1)]);
            local[1].copy_from_slice(&encoded[EMBED * j..EMBED * (j + 1)]);
            local[2].copy_from_slice(&encoded[EMBED * (j + 2)..EMBED * (j + 3)]);
            f[LOCAL - 1] = self.activity;
            let h = linear::<HIDDEN>(f, local_weights, local_bias).map(|v| v.max(0.));
            sigmoid(linear::<1>(&h, head, head_bias)[0]).max(0.025)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use realfft::num_complex::Complex32;

    #[test]
    fn both_heads_match_pytorch_after_recurrent_steps() -> Result<()> {
        // Fixed nonzero spectra exercise the band edges, GRU gate order,
        // temporal features and reset. Values are from the export checkpoint.
        let mut mask = Mask::new()?;
        // The six gains are all above the minimum, so clipping cannot hide a mapping error.
        let expected = [
            0.03215357, 0.07245155, 0.07592816, 0.1475539, 0.2722094, 0.3210344, 0.5748054,
        ];
        for _ in 0..2 {
            mask.reset();
            let mut last = [0.; BANDS];
            for t in 0..7 {
                let spectrum = |seed: usize| -> Spectrum {
                    std::array::from_fn(|k| {
                        let r = ((17 * k + 13 * t + 5 * seed) % 59) as f32 - 20.;
                        let i = ((19 * k + 31 * t + 7 * seed) % 53) as f32 - 27.;
                        let decay = 1.0 / ((1 + k) * (1 + k)) as f32;
                        Complex32::new(r / 32., i / 64.) * decay * if seed == 2 { 0.25 } else { 1. }
                    })
                };
                last = mask.predict(&spectrum(1), &spectrum(2), &spectrum(3));
            }
            let actual = [
                mask.activity,
                last[0],
                last[7],
                last[18],
                last[31],
                last[42],
                last[47],
            ];
            for (v, w) in actual.into_iter().zip(expected) {
                assert!((v - w).abs() < 2e-5, "actual {v}, expected {w}");
            }
        }
        Ok(())
    }
}
