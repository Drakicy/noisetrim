//! Streaming DPDFNet-2 at its native 48 kHz rate.

use std::{io::Read, sync::Arc};

use anyhow::{Context, Result, ensure};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use tract_onnx::prelude::*;

use super::{Frame, HOP, RATE, mean_power};
mod history;
mod preview;
pub(crate) use history::History;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod native;

// The exported graph delays four spectra. The streaming STFT adds one hop.
pub(super) const DELAY_HOPS: usize = 5;
const WINDOW: usize = 2 * HOP;
const BINS: usize = HOP + 1;
const SPECTRUM_SIZE: usize = BINS * 2;
const TARGET_RMS: f32 = 0.031_622_775; // −30 dBFS
const POWER_DECAY_PER_HOP: f32 = 0.986_28; // 6 dB/s at 100 hops/s

#[derive(Clone, Default)]
struct InputLevel {
    power: f32,
    quiet_hops: u8,
}

impl InputLevel {
    fn gain(&mut self, input: &Frame, before_echo: Option<&Frame>) -> f32 {
        const MAX_GAIN: f32 = 31.622_776; // +30 dB
        let (energy, peak) = input
            .iter()
            .fold((0.0_f32, 0.0_f32), |(energy, peak), &sample| {
                (energy + sample * sample, peak.max(sample.abs()))
            });
        let current = energy / HOP as f32;
        // A loud transient can otherwise hide a soft voice for seconds.
        // Start fast recovery only from a loud level (−20 dBFS or more).
        // Require a sustained 25 dB drop at the microphone itself, so
        // successful echo cancellation cannot trigger a rapid boost.
        let loud_or_recovering = self.power >= 0.01 || self.quiet_hops != 0;
        let quiet = self.power * 0.003_162_278;
        self.quiet_hops = if loud_or_recovering
            && current < quiet
            && before_echo.is_none_or(|mic| mean_power(mic) < quiet)
        {
            self.quiet_hops.saturating_add(1)
        } else {
            0
        };
        let held = if self.quiet_hops > 5 {
            // After 50 ms, recover up to 2 dB per hop from unity gain.
            self.power.min(TARGET_RMS * TARGET_RMS) * 0.630_957_37
        } else {
            self.power * POWER_DECAY_PER_HOP
        };
        self.power = current.max(held);
        (TARGET_RMS / self.power.sqrt().max(TARGET_RMS / MAX_GAIN))
            .max(1.0)
            .min((0.98 / peak).max(1.0))
    }
}

fn onnx_model() -> Result<impl Read> {
    #[cfg(noisetrim_external_models)]
    return super::open_model_resource("dpdfnet.onnx");
    #[cfg(not(noisetrim_external_models))]
    Ok(include_bytes!("dpdfnet2_48khz_hr.onnx").as_slice())
}

const MODEL_HASH: &str = "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b";

fn graph_matches() -> Result<bool> {
    use std::sync::OnceLock;
    static KNOWN: OnceLock<bool> = OnceLock::new();
    if let Some(&known) = KNOWN.get() {
        return Ok(known);
    }
    let known = hash(onnx_model()?)? == MODEL_HASH;
    let _ = KNOWN.set(known);
    Ok(known)
}

fn hash(mut source: impl Read) -> Result<String> {
    use ring::digest::{self, SHA256};
    let mut digest = digest::Context::new(&SHA256);
    let mut buffer = [0; 32 * 1024];
    loop {
        let count = source.read(&mut buffer)?;
        if count == 0 {
            return Ok(digest
                .finish()
                .as_ref()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect());
        }
        digest.update(&buffer[..count]);
    }
}

enum Model {
    Tract(Box<TypedRunnableModel<TypedModel>>),
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    ))]
    Native(std::sync::Mutex<native::NativeModel>),
}

impl Model {
    fn run(
        &self,
        spectrum: &[f32; SPECTRUM_SIZE],
        state: &[f32],
        output: &mut [f32; SPECTRUM_SIZE],
        next_state: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Tract(model) => {
                let spectrum = Tensor::from_shape(&[1, 1, BINS, 2], spectrum)?;
                let state = Tensor::from_shape(&[state.len()], state)?;
                let result = model.run(tvec!(spectrum.into(), state.into()))?;
                output.copy_from_slice(result[0].as_slice::<f32>()?);
                next_state.copy_from_slice(result[1].as_slice::<f32>()?);
                Ok(())
            }
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                target_arch = "x86_64"
            ))]
            Self::Native(model) => model
                .lock()
                .map_err(|_| anyhow::anyhow!("DPDFNet worker lock poisoned"))?
                .run(spectrum, state, output, next_state),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Denoiser {
    model: Arc<Model>,
    initial_state: Arc<[f32]>,
    steps: preview::Steps,
    corrected: bool,
    pending: usize,
    preview_gain: f32,
    analysis: Arc<dyn RealToComplex<f32>>,
    synthesis: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    window: [f32; WINDOW],
    input_history: Frame,
    overlap: Frame,
    input_level: InputLevel,
    inverse_gain: [f32; DELAY_HOPS + 1],
    recovery: super::echo::Recovery,
    #[cfg(test)]
    pub(crate) trace: Option<Trace>,
}

impl Denoiser {
    pub(crate) fn new() -> Result<Self> {
        let (model, initial) = Self::prepare_model()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let analysis = planner.plan_fft_forward(WINDOW);
        let synthesis = planner.plan_fft_inverse(WINDOW);
        let scratch =
            vec![Complex32::default(); analysis.get_scratch_len().max(synthesis.get_scratch_len())];
        let window = std::array::from_fn(|i| {
            let phase = std::f64::consts::PI * (i as f64 + 0.5) / WINDOW as f64;
            (std::f64::consts::FRAC_PI_2 * phase.sin().powi(2)).sin() as f32
        });
        Ok(Self {
            model: Arc::new(model),
            steps: preview::Steps::new(&initial, graph_matches()?),
            corrected: false,
            pending: 0,
            preview_gain: 1.,
            initial_state: initial.into(),
            analysis,
            synthesis,
            scratch,
            window,
            input_history: [0.0; HOP],
            overlap: [0.0; HOP],
            input_level: InputLevel::default(),
            inverse_gain: [1.0; DELAY_HOPS + 1],
            recovery: super::echo::Recovery::new(),
            #[cfg(test)]
            trace: None,
        })
    }

    fn prepare_model() -> Result<(Model, Vec<f32>)> {
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        if native::NativeModel::is_supported() {
            let (model, initial) = native::NativeModel::new()?;
            return Ok((Model::Native(std::sync::Mutex::new(model)), initial));
        }
        Self::prepare_tract()
    }

    fn prepare_tract() -> Result<(Model, Vec<f32>)> {
        let onnx = tract_onnx::onnx();
        let (proto, initial) = Self::read_onnx(&onnx)?;
        let model = onnx
            .model_for_proto_model(&proto)?
            .with_input_fact(0, f32::fact([1, 1, BINS, 2]).into())?
            .with_input_fact(1, f32::fact([initial.len()]).into())?
            .into_optimized()
            .context("Optimize DPDFNet-2")?
            .into_runnable()?;
        Ok((Model::Tract(Box::new(model)), initial))
    }

    fn read_onnx(onnx: &tract_onnx::Onnx) -> Result<(tract_onnx::pb::ModelProto, Vec<f32>)> {
        let proto = onnx
            .proto_model_for_read(&mut onnx_model()?)
            .context("Read DPDFNet-2 ONNX")?;
        let metadata = |key| {
            proto
                .metadata_props
                .iter()
                .find(|property| property.key == key)
                .map(|property| property.value.as_str())
                .with_context(|| format!("Missing DPDFNet-2 metadata {key}"))
        };
        ensure!(
            metadata("sample_rate")?.parse::<usize>()? == RATE
                && metadata("n_fft")?.parse::<usize>()? == WINDOW
                && metadata("hop_length")?.parse::<usize>()? == HOP
                && metadata("window_type")? == "vorbis",
            "Unexpected DPDFNet-2 analysis settings"
        );
        let state_size = metadata("state_size")?.parse::<usize>()?;
        let mut initial = Vec::new();
        for (size_key, init_key) in [
            ("erb_norm_state_size", "erb_norm_init"),
            ("spec_norm_state_size", "spec_norm_init"),
        ] {
            let size = metadata(size_key)?.parse::<usize>()?;
            let values = metadata(init_key)?
                .split(',')
                .map(str::parse::<f32>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(values.len() == size, "Invalid DPDFNet-2 state {init_key}");
            initial.extend(values);
        }
        ensure!(initial.len() <= state_size, "Invalid DPDFNet-2 state size");
        initial.resize(state_size, 0.0);
        Ok((proto, initial))
    }

    #[cfg(test)]
    pub(super) fn set_recovery_weights(&mut self, weights: &[u8]) -> Result<()> {
        self.recovery.set_test_weights(weights)
    }

    pub(super) fn reset(&mut self) {
        self.steps.reset(&self.initial_state);
        self.corrected = false;
        self.input_history.fill(0.0);
        self.pending = 0;
        self.preview_gain = 1.;
        self.overlap.fill(0.0);
        self.input_level = InputLevel::default();
        self.inverse_gain.fill(1.0);
        self.recovery.reset();
    }

    fn analyze(&mut self, last: &mut Frame, input: &Frame, gain: f32) -> Result<[Complex32; BINS]> {
        let mut samples = [0.; WINDOW];
        for i in 0..HOP {
            samples[i] = last[i] * self.window[i];
            last[i] = input[i] * gain;
            samples[i + HOP] = last[i] * self.window[i + HOP];
        }
        let mut spectrum = [Complex32::default(); BINS];
        self.analysis
            .process_with_scratch(&mut samples, &mut spectrum, &mut self.scratch)?;
        Ok(spectrum)
    }

    fn pack(spectrum: &[Complex32; BINS]) -> [f32; SPECTRUM_SIZE] {
        std::array::from_fn(|i| {
            if i % 2 == 0 {
                spectrum[i / 2].re
            } else {
                spectrum[i / 2].im
            }
        })
    }

    fn inverse(&mut self, input: &[f32; SPECTRUM_SIZE]) -> Result<[f32; WINDOW]> {
        let mut samples = [0.; WINDOW];
        let mut spectrum = [Complex32::default(); BINS];
        for (bin, &[real, imaginary]) in spectrum.iter_mut().zip(input.as_chunks::<2>().0) {
            *bin = Complex32::new(real, imaginary);
        }
        // A real inverse FFT uses only the real parts at DC and Nyquist.
        spectrum[0].im = 0.0;
        spectrum[BINS - 1].im = 0.0;
        self.synthesis
            .process_with_scratch(&mut spectrum, &mut samples, &mut self.scratch)?;

        Ok(samples)
    }

    pub(super) fn process(
        &mut self,
        history: &History,
        alignment: usize,
        output: &mut Frame,
    ) -> Result<()> {
        let extra = alignment.saturating_sub(DELAY_HOPS * HOP);
        let requested = alignment.div_ceil(HOP).min(DELAY_HOPS);
        let advance = requested.min(self.pending + 1);
        // Consume each captured block just once. Increasing the hold leaves
        // the committed state untouched until the microphone catches up.
        // On release, process the waiting blocks in chronological order.
        let mut last = self.input_history;
        for block in (advance..=self.pending).rev() {
            let age = extra + block * HOP;
            let input = history.cleaned(age);
            let mic = history.microphone(age);
            let hint = history.speech(age);
            let gain = self.input_level.gain(input, Some(mic));
            let spectrum = self.analyze(&mut last, input, gain)?;
            let packed = Self::pack(&spectrum);
            self.steps.commit(&self.model, &packed)?;
            self.corrected = input != mic;
            self.inverse_gain.rotate_left(1);
            self.inverse_gain[DELAY_HOPS] = gain.recip();
            let power = mean_power(mic);
            self.preview_gain = ((mean_power(input) + 1e-10) / (power + 1e-10))
                .sqrt()
                .min(1.);
            self.recovery.push(spectrum, hint, power * gain * gain);
            #[cfg(test)]
            if let Some(trace) = &mut self.trace {
                trace.input.extend([gain, power]);
                if let Some(x) = hint {
                    trace.input.extend([x.probability, x.quality]);
                    trace.input.extend(&x.gains);
                } else {
                    trace.input.push(-1.);
                    trace.input.extend([0.; 49]);
                }
                trace.input.extend(&packed);
            }
        }
        self.input_history = last;
        self.pending = advance;

        #[cfg(test)]
        let recover = self.trace.is_none();
        #[cfg(not(test))]
        let recover = true;
        let mut last_gain = 1.;
        // Only use samples already captured as provisional future context.
        // Commit neither their level estimates nor the provisional RNN state.
        let skip = self.steps.shortcut(advance, self.corrected);
        let count = advance - skip;
        let mut level = self.input_level.clone();
        for (i, block) in (skip..advance).rev().enumerate() {
            let source = history.microphone(extra + block * HOP);
            let preview = source.map(|x| x * self.preview_gain);
            let gain = level.gain(&preview, Some(source));
            let spec = self.analyze(&mut last, &preview, gain)?;
            self.steps.predict(&self.model, &Self::pack(&spec), i)?;
        }
        self.steps.trim(count);
        if advance == DELAY_HOPS {
            // The oldest frame was only provisional last time. It now
            // has a real AEC result. Reconstruct the second half of its
            // window before overlap-adding the next one.
            let mut previous = self.steps.output(advance - 1, skip.saturating_sub(1));
            if recover {
                last_gain = self.recovery.apply(DELAY_HOPS - 1, &mut previous);
            }
            let samples = self.inverse(&previous)?;
            for (i, dst) in self.overlap.iter_mut().enumerate() {
                *dst = samples[HOP + i] * self.window[HOP + i];
            }
        }
        let mut enhanced = self.steps.output(advance, skip);
        #[cfg(test)]
        if let Some(trace) = &mut self.trace {
            trace.output.extend([extra as f32, advance as f32]);
            trace.output.extend(&enhanced);
        }
        if recover && advance < DELAY_HOPS {
            self.recovery.apply(advance, &mut enhanced);
        } else if last_gain != 1. {
            // At maximum hold only the preceding window has a committed
            // AEC result. Use its gain on both halves of this output hop.
            for x in &mut enhanced {
                *x *= last_gain;
            }
        }
        let samples = self.inverse(&enhanced)?;
        let inverse = self.inverse_gain[advance] / WINDOW as f32;
        for (i, sample) in output.iter_mut().enumerate() {
            *sample = (samples[i] * self.window[i] + self.overlap[i]) * inverse;
            self.overlap[i] = samples[HOP + i] * self.window[HOP + i];
        }
        Ok(())
    }
}

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct Trace {
    input: Vec<f32>,
    output: Vec<f32>,
}

#[cfg(test)]
impl Trace {
    pub(crate) fn interleaved(mut self) -> Vec<f32> {
        const PRE: usize = 52 + SPECTRUM_SIZE;
        const POST: usize = 2 + SPECTRUM_SIZE;
        let n = self.output.len() / POST;
        self.input.resize(n * PRE, 0.);
        let mut stream = Vec::with_capacity(n * (PRE + POST));
        for (x, y) in self
            .input
            .as_chunks::<PRE>()
            .0
            .iter()
            .zip(self.output.as_chunks::<POST>().0)
        {
            stream.extend_from_slice(&y[..2]);
            stream.extend_from_slice(x);
            stream.extend_from_slice(&y[2..]);
        }
        stream
    }
}

#[test]
fn level_recovery_requires_a_sustained_drop_before_echo_cancellation() {
    let loud = [0.2; HOP];
    let silence = [0.; HOP];
    let mut level = InputLevel::default();
    assert_eq!(level.gain(&[0.05; HOP], None), 1.);
    for _ in 0..20 {
        assert_eq!(level.gain(&silence, None), 1.);
    }
    assert_eq!(level.gain(&loud, None), 1.);
    for _ in 0..50 {
        assert_eq!(level.gain(&silence, Some(&loud)), 1.);
    }
    for _ in 0..5 {
        assert_eq!(level.gain(&silence, Some(&silence)), 1.);
    }
    assert!((level.gain(&silence, Some(&silence)) - 1.259).abs() < 0.001);
    for _ in 0..15 {
        level.gain(&silence, None);
    }
    assert!((level.gain(&silence, None) - 31.623).abs() < 0.001);
    assert_eq!(level.gain(&loud, None), 1.);
    assert_eq!(level.gain(&silence, None), 1.);
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[test]
fn selects_native_dpdfnet_on_compatible_cpus() -> Result<()> {
    let mut model = Denoiser::new()?;
    let supports_native = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    assert_eq!(matches!(&*model.model, Model::Native(_)), supports_native);
    if supports_native {
        let (_, expected) = Denoiser::read_onnx(&tract_onnx::onnx())?;
        assert_eq!(expected.len(), model.initial_state.len());
        assert!(
            expected
                .iter()
                .zip(model.initial_state.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-6)
        );
    } else {
        let mut output = [0.0; HOP];
        let mut history = History::new();
        for _ in 0..=DELAY_HOPS {
            history.push(&[0.01; HOP], None);
            model.process(&history, 0, &mut output)?;
        }
        assert!(output.iter().all(|sample| sample.is_finite()));
        assert!(output.iter().any(|sample| *sample != 0.0));
    }
    Ok(())
}
