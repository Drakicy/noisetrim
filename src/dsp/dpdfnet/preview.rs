//! DPDFNet-2 returns the spectrum four hops behind its input. Late
//! loopback can consume some of those hops. Only a *corrected* microphone
//! block may advance the committed state. A preview uses available capture
//! as provisional context and may be discarded on the next callback.
use super::{BINS, DELAY_HOPS, Model, SPECTRUM_SIZE, WINDOW};
use anyhow::{Context, Result};

type Packed = [f32; SPECTRUM_SIZE];

#[derive(Clone)]
struct Step {
    input: Packed,
    output: Packed,
    state: Vec<f32>,
}

impl Step {
    fn new(state: Vec<f32>) -> Box<Self> {
        Box::new(Self {
            state,
            input: [0.; SPECTRUM_SIZE],
            output: [0.; SPECTRUM_SIZE],
        })
    }
}

/// A common prefix of identical spectra gives identical recurrent states.
/// Keep those predictions, even when loopback changes its delivery cadence.
/// Allocate all scratch space when loading the model.
#[derive(Clone)]
pub(super) struct Steps {
    current: Box<Step>,
    pending: [Box<Step>; DELAY_HOPS],
    valid: usize,
    pinned: bool,
}

impl Steps {
    pub fn new(initial: &[f32], pinned: bool) -> Self {
        Self {
            current: Step::new(initial.to_vec()),
            pending: std::array::from_fn(|_| Step::new(vec![0.; initial.len()])),
            valid: 0,
            pinned: pinned && initial.len() == STATE_SIZE,
        }
    }

    pub fn reset(&mut self, initial: &[f32]) {
        self.current.state.copy_from_slice(initial);
        self.current.output.fill(0.);
        self.valid = 0;
    }

    pub fn commit(&mut self, model: &Model, input: &Packed) -> Result<()> {
        self.predict(model, input, 0)?;
        std::mem::swap(&mut self.current, &mut self.pending[0]);
        if self.valid > 1 {
            self.pending.rotate_left(1);
        }
        self.valid -= 1;
        Ok(())
    }

    pub fn predict(&mut self, model: &Model, input: &Packed, index: usize) -> Result<()> {
        debug_assert!(index <= self.valid);
        let (before, rest) = self.pending.split_at_mut(index);
        let step = &mut rest[0];
        if index < self.valid && step.input == *input {
            return Ok(());
        }
        // A single changed input invalidates all later predictions.
        self.valid = index;
        let previous = before.last().unwrap_or(&self.current);
        model
            .run(input, &previous.state, &mut step.output, &mut step.state)
            .context("Run DPDFNet-2")?;
        step.input = *input;
        self.valid += 1;
        Ok(())
    }

    pub fn trim(&mut self, count: usize) {
        debug_assert!(self.valid >= count);
        self.valid = count;
    }

    /// The pinned model already has the last two deep filters. Use them
    /// only when echo cancellation has actually changed the microphone.
    /// Dry speech must follow the exact ordinary denoiser path.
    pub fn shortcut(&self, advance: usize, corrected: bool) -> usize {
        if self.pinned && corrected {
            advance.min(2)
        } else {
            0
        }
    }

    pub fn output(&self, advance: usize, shortcut: usize) -> Packed {
        let n = advance - shortcut;
        debug_assert!(n <= self.valid);
        let step = if n == 0 {
            &self.current
        } else {
            &self.pending[n - 1]
        };
        if shortcut == 0 {
            step.output
        } else {
            synthesize(&step.state, shortcut)
        }
    }
}

// Layout of the pinned DPDFNet-2 export, also used in the W7A8 runtime.
// See generated_model.c, graph operations 308–352. State after frame t
// contains the three raw spectra t-2..t, three sets of five complex taps,
// then the five masked spectra t-6..t-2. The model scales spectra by 1/960.
const LOW: usize = 96;
const TAPS: usize = 5;
const RAW: usize = 45_860;
const COEFFICIENTS: usize = RAW + 3 * SPECTRUM_SIZE;
const MASKED: usize = COEFFICIENTS + 3 * TAPS * LOW * 2;
const STATE_SIZE: usize = MASKED + TAPS * SPECTRUM_SIZE;

/// Reconstruct the output centered at t-4+ahead. The target's own mask
/// and all five complex filter taps are already known. Only the one or
/// two future low-frequency context taps need an estimated mask. Use the
/// latest available mask at each bin. No estimate feeds recurrent state.
fn synthesize(state: &[f32], ahead: usize) -> Packed {
    debug_assert_eq!(state.len(), STATE_SIZE);
    debug_assert!(ahead <= 2);
    let raw = &state[RAW..COEFFICIENTS];
    let filters = &state[COEFFICIENTS + ahead * TAPS * LOW * 2..MASKED];
    let masked = &state[MASKED..];
    let mut output = [0.; SPECTRUM_SIZE];
    const WIDTH: usize = BINS * 2;
    for (i, bin) in output.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let j = 2 * i;
        if i >= LOW {
            let at = (2 + ahead) * WIDTH + j;
            bin[0] = masked[at] * WINDOW as f32;
            bin[1] = masked[at + 1] * WINDOW as f32;
            continue;
        }
        let last = (TAPS - 1) * WIDTH + j;
        let dot = raw[j] * masked[last] + raw[j + 1] * masked[last + 1];
        let energy = raw[j] * raw[j] + raw[j + 1] * raw[j + 1];
        let gain = (dot / (energy + 1e-22)).clamp(0., 1.);
        for k in 0..TAPS {
            let frame = k + ahead;
            let (re, im) = if frame < TAPS {
                let at = frame * WIDTH + j;
                (masked[at], masked[at + 1])
            } else {
                let at = (frame - (TAPS - 1)) * WIDTH + j;
                (raw[at] * gain, raw[at + 1] * gain)
            };
            let w = 2 * LOW * k + j;
            bin[0] += re * filters[w] - im * filters[w + 1];
            bin[1] += re * filters[w + 1] + im * filters[w];
        }
        bin[0] *= WINDOW as f32;
        bin[1] *= WINDOW as f32;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::dpdfnet::{Denoiser, HOP, RATE, graph_matches};

    fn verify(model: &Model, initial: &[f32], frames: &[Packed]) -> Result<()> {
        assert_eq!(initial.len(), STATE_SIZE);
        let mut steps = Steps::new(initial, graph_matches()?);
        assert_eq!(steps.shortcut(5, true), 2);
        assert_eq!(steps.shortcut(1, true), 1);
        assert_eq!(steps.shortcut(3, false), 0);
        let mut later = Vec::new();
        let mut energy = 0.;
        for (i, frame) in frames.iter().enumerate() {
            steps.commit(model, frame)?;
            let exact = steps.output(0, 0);
            let derived = synthesize(&steps.current.state, 0);
            for (p, q) in exact.iter().zip(derived) {
                assert!((*p - q).abs() <= 1e-5, "decoded filter {p} vs {q}");
                energy += p * p;
            }
            // Both the current masked spectrum and all taps for the
            // low-frequency filter must be present in the committed state.
            let (now, next) = (
                synthesize(&steps.current.state, 1),
                synthesize(&steps.current.state, 2),
            );
            assert!(now.iter().chain(&next).all(|s| s.is_finite()));
            later.push([now, next]);
            for ahead in 1..=i.min(2) {
                let predicted = &later[i - ahead][ahead - 1];
                for k in 2 * LOW..SPECTRUM_SIZE {
                    assert!((predicted[k] - exact[k]).abs() <= 1.0e-5);
                }
            }
        }
        assert!(
            energy > 0.1,
            "test contains too little speech energy ({energy})"
        );
        // Any change to the preview's first normalized input invalidates
        // all later states, including an otherwise identical second input.
        steps.reset(initial);
        let x = [0.1; SPECTRUM_SIZE];
        let y = [0.7; SPECTRUM_SIZE];
        let z = [0.5; SPECTRUM_SIZE];
        steps.predict(model, &x, 0)?;
        steps.predict(model, &y, 1)?;
        steps.predict(model, &z, 2)?;
        steps.commit(model, &x)?;
        assert_eq!(steps.valid, 2);
        steps.commit(model, &z)?;
        assert_eq!(steps.valid, 0);
        steps.commit(model, &y)?;
        let state = steps.current.state.clone();
        steps.reset(initial);
        for frame in [x, z, y] {
            steps.commit(model, &frame)?;
        }
        assert!(state == steps.current.state);
        Ok(())
    }

    #[test]
    fn pinned_spectral_layout_and_preview_state() -> Result<()> {
        // A harmonic glide with a little noise survives the denoiser.
        // Pure white noise could give a trivial all-zero comparison.
        let mut denoiser = Denoiser::new()?;
        let mut frames = Vec::new();
        let mut last = [0.; HOP];
        let mut seed = 0xed41_2741u32;
        for i in 0..30 {
            let frame = std::array::from_fn(|k| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let t = (i * HOP + k) as f32 / RATE as f32;
                let angle = std::f32::consts::TAU * t * (106. + t * 153.);
                let noise = seed as i32 as f32 * 1.0e-12;
                (1..=16).fold(noise, |y, j| {
                    let h = j as f32;
                    y + 0.045 * (angle * h).sin() / h
                })
            });
            frames.push(Denoiser::pack(&denoiser.analyze(&mut last, &frame, 1.)?));
        }
        verify(&denoiser.model, &denoiser.initial_state, &frames)?;
        if !matches!(*denoiser.model, Model::Tract(_)) {
            let (model, init) = Denoiser::prepare_tract()?;
            verify(&model, &init, &frames)?;
        }
        Ok(())
    }

    #[test]
    fn different_graph_or_layout_always_uses_full_inference() {
        for (size, pinned) in [(STATE_SIZE - 1, true), (STATE_SIZE, false)] {
            let steps = Steps::new(&vec![0.; size], pinned);
            assert_eq!(steps.shortcut(5, true), 0);
        }
    }
}
