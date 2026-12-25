//! Causal frequency-aware GRU with a local speech activity head and a
//! residual echo mask. The packed matrices are input-major for SIMD.
use super::{HOP, Spectrum};
#[cfg(any(test, noisetrim_external_models))]
use anyhow::Context;
use anyhow::{Result, ensure};
pub(super) const BANDS: usize = 48;
const STATE: usize = 128;
const INPUT: usize = 24;
const EMBED: usize = 8;
const LOCAL: usize = INPUT + 5 * EMBED + 1;
const HIDDEN: usize = 32;
const ENCODED: usize = EMBED * BANDS;
const GATES: usize = 3 * STATE;
const WORDS: usize = 249_386;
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
        0x78, 0x10, 0xbd, 0xdc, 0x21, 0xc0, 0x9f, 0x6f, 0xae, 0xff, 0xee, 0xdd, 0x38, 0xb6, 0x45,
        0xfc, 0x25, 0x72, 0x19, 0xa6, 0x3b, 0x18, 0x80, 0x29, 0x3a, 0x59, 0xca, 0xe5, 0x8f, 0x11,
        0x46, 0x08,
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
    #[cfg(noisetrim_external_models)]
    let bytes = read_packaged_weights(super::super::open_model_resource(super::WEIGHTS_FILE)?)?;
    #[cfg(not(noisetrim_external_models))]
    let bytes: &[u8; BYTES] = include_bytes!("weights.f32");
    Ok(decode(bytes.as_ref()))
}

pub(super) fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

pub(super) fn linear<const O: usize>(x: &[f32], weights: &[f32], bias: &[f32]) -> [f32; O] {
    debug_assert_eq!(weights.len(), x.len() * O);
    let output = bias.try_into().unwrap();
    let rows = weights.as_chunks::<O>().0;
    #[cfg(target_arch = "x86_64")]
    if O >= 16 && is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU and OS support the target feature checked above.
        return unsafe { linear_avx2(x, rows, output) };
    }
    accumulate(x, rows, output)
}

#[inline(always)]
fn accumulate<const O: usize>(x: &[f32], rows: &[[f32; O]], mut output: [f32; O]) -> [f32; O] {
    for (&input, row) in x.iter().zip(rows) {
        for (sum, &w) in output.iter_mut().zip(row) {
            *sum += input * w;
        }
    }
    output
}

// Four input rows share each load and store of the output. Preserve the
// order of additions and let the compiler vectorize across outputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn linear_avx2<const O: usize>(x: &[f32], rows: &[[f32; O]], mut output: [f32; O]) -> [f32; O] {
    let (main, tail) = x.as_chunks::<4>();
    let (groups, last) = rows.as_chunks::<4>();
    for (inputs, group) in main.iter().zip(groups) {
        for (j, out) in output.iter_mut().enumerate() {
            let mut value = *out;
            for k in 0..4 {
                value += inputs[k] * group[k][j];
            }
            *out = value;
        }
    }
    accumulate(tail, last, output)
}

pub(super) fn sigmoid(z: f32) -> f32 {
    1. / (1. + (-z).exp())
}

#[derive(Default, Clone, Copy)]
struct History {
    envelope: [f32; 4],
    smooth: [f32; 4],
    slow: [f32; 3],
    fast: [f32; 2],
    past: [[f32; EMBED]; 5],
}

pub(super) fn log_power(power: f32) -> f32 {
    0.25 * (power + 1e-10).log10()
}

pub(super) type Features = [[f32; INPUT]; BANDS];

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
    #[cfg(test)]
    pub(super) fn set_test_weights(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() == BYTES, "Wrong checkpoint size");
        let weights = decode(bytes);
        ensure!(
            weights.iter().all(|x| x.is_finite()),
            "Non-finite checkpoint"
        );
        self.weights = weights;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.state.fill(0.);
        self.history.fill(History::default());
        self.cross.fill([super::Complex32::default(); 3]);
        self.activity = 0.;
    }
    pub fn features(
        &mut self,
        render: &Spectrum,
        echo: &Spectrum,
        residual: &Spectrum,
    ) -> Features {
        let mut features = [[0.; INPUT]; BANDS];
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
        for f in &mut features {
            f[17] = f[0] - wide[0];
            f[18] = f[3] - wide[3];
            f[19] = f[2] - wide[2];
        }
        features
    }

    pub fn predict(&mut self, features: &Features) -> [f32; BANDS] {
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
        for (j, f) in features.iter().enumerate() {
            let embedding = linear::<EMBED>(f, enc, enc_bias);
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
            let mut f = [0.; LOCAL];
            f[..INPUT].copy_from_slice(&features[j]);
            let (local, _) = f[INPUT..].as_chunks_mut::<EMBED>();
            local[0].copy_from_slice(&context[EMBED * j..EMBED * (j + 1)]);
            local[1].copy_from_slice(&encoded[EMBED * j..EMBED * (j + 1)]);
            local[2].copy_from_slice(&encoded[EMBED * (j + 2)..EMBED * (j + 3)]);
            let past = &mut self.history[j].past;
            local[3] = past[0];
            local[4] =
                std::array::from_fn(|i| (past[1][i] + past[2][i] + past[3][i] + past[4][i]) * 0.25);
            past.rotate_right(1);
            past[0].copy_from_slice(&encoded[EMBED * (j + 1)..EMBED * (j + 2)]);
            f[LOCAL - 1] = self.activity;
            let h = linear::<HIDDEN>(&f, local_weights, local_bias).map(|v| v.max(0.));
            sigmoid(linear::<1>(&h, head, head_bias)[0]).max(0.025)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use realfft::num_complex::Complex32;

    #[test]
    fn dense_layers_preserve_the_portable_sum_order() {
        fn check<const O: usize>() {
            let mut seed = 0xfe12_674a_u32;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as i32 as f32 * 4.0e-10
            };
            for n in [1, 2, 3, 4, 17, 24, 53, 65, STATE, ENCODED] {
                let x = (0..n).map(|_| next()).collect::<Vec<_>>();
                let weights = (0..n * O).map(|_| next()).collect::<Vec<_>>();
                let bias: [f32; O] = std::array::from_fn(|_| next());
                let result = linear::<O>(&x, &weights, &bias);
                let expected = accumulate(&x, weights.as_chunks::<O>().0, bias);
                assert_eq!(result.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
        check::<1>();
        check::<EMBED>();
        check::<HIDDEN>();
        check::<GATES>();
        check::<ENCODED>();
    }

    #[test]
    fn both_heads_match_pytorch_after_recurrent_steps() -> Result<()> {
        // Fixed nonzero spectra exercise the band edges, GRU gate order,
        // temporal features and reset. Values are from the export checkpoint.
        let mut mask = Mask::new()?;
        let expected = [
            0.5195134,
            0.056180216,
            0.33240926,
            0.7151662,
            0.77532333,
            0.66693765,
            0.06465036,
        ];
        for _ in 0..2 {
            mask.reset();
            let mut last = [0.; BANDS];
            for t in 0..32 {
                let spectrum = |seed: usize| -> Spectrum {
                    std::array::from_fn(|k| {
                        let r = ((17 * k + 13 * t + 5 * seed) % 59) as f32 - 20.;
                        let i = ((19 * k + 31 * t + 7 * seed) % 53) as f32 - 27.;
                        // A residual onset exercises both heads above the gain floor.
                        let scale = match seed {
                            2 => 0.25,
                            3 if t >= 27 => 16.,
                            3 => 0.025,
                            _ => 1.,
                        };
                        Complex32::new(r / 32., i / 64.) * (scale / (1 + k) as f32)
                    })
                };
                let features = mask.features(&spectrum(1), &spectrum(2), &spectrum(3));
                last = mask.predict(&features);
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
