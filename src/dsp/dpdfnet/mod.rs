//! Streaming DPDFNet-2 at its native 48 kHz rate.

use std::{io::Read, sync::Arc};

use anyhow::{Context, Result, ensure};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use tract_onnx::prelude::*;

use super::{Frame, HOP, RATE, tracked_input_gain};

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

fn onnx_model() -> Result<impl Read> {
    #[cfg(noisetrim_external_models)]
    return super::open_model_resource("dpdfnet2_48khz_hr.onnx");
    #[cfg(not(noisetrim_external_models))]
    Ok(include_bytes!("dpdfnet2_48khz_hr.onnx").as_slice())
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
    state: Vec<f32>,
    next_state: Vec<f32>,
    analysis: Arc<dyn RealToComplex<f32>>,
    synthesis: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    window: [f32; WINDOW],
    input_history: Frame,
    overlap: Frame,
    input_power: f32,
    inverse_gain: [f32; DELAY_HOPS],
}

impl Denoiser {
    pub(crate) fn new() -> Result<Self> {
        let (model, initial) = Self::prepare_model()?;
        let state_size = initial.len();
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
            state: initial.clone(),
            next_state: vec![0.0; state_size],
            initial_state: initial.into(),
            analysis,
            synthesis,
            scratch,
            window,
            input_history: [0.0; HOP],
            overlap: [0.0; HOP],
            input_power: 0.0,
            inverse_gain: [1.0; DELAY_HOPS],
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

    pub(super) fn reset(&mut self) {
        self.state.copy_from_slice(&self.initial_state);
        self.input_history.fill(0.0);
        self.overlap.fill(0.0);
        self.input_power = 0.0;
        self.inverse_gain.fill(1.0);
    }

    pub(super) fn process(&mut self, input: &Frame, output: &mut Frame) -> Result<()> {
        let gain = tracked_input_gain(
            input,
            &mut self.input_power,
            TARGET_RMS,
            POWER_DECAY_PER_HOP,
        );
        let mut samples = [0.0; WINDOW];
        let (previous, current) = samples.split_at_mut(HOP);
        for i in 0..HOP {
            previous[i] = self.input_history[i] * self.window[i];
            let normalized = input[i] * gain;
            self.input_history[i] = normalized;
            current[i] = normalized * self.window[HOP + i];
        }

        let mut spectrum = [Complex32::default(); BINS];
        self.analysis
            .process_with_scratch(&mut samples, &mut spectrum, &mut self.scratch)?;
        let packed: [f32; SPECTRUM_SIZE] = std::array::from_fn(|i| {
            if i % 2 == 0 {
                spectrum[i / 2].re
            } else {
                spectrum[i / 2].im
            }
        });
        let mut enhanced = [0.0; SPECTRUM_SIZE];
        self.model
            .run(&packed, &self.state, &mut enhanced, &mut self.next_state)
            .context("Run DPDFNet-2")?;
        std::mem::swap(&mut self.state, &mut self.next_state);
        for (bin, &[real, imaginary]) in spectrum.iter_mut().zip(enhanced.as_chunks::<2>().0) {
            *bin = Complex32::new(real, imaginary);
        }
        // A real inverse FFT uses only the real parts at DC and Nyquist.
        spectrum[0].im = 0.0;
        spectrum[BINS - 1].im = 0.0;
        self.synthesis
            .process_with_scratch(&mut spectrum, &mut samples, &mut self.scratch)?;

        let inverse = self.inverse_gain[0] / WINDOW as f32;
        self.inverse_gain.rotate_left(1);
        self.inverse_gain[DELAY_HOPS - 1] = gain.recip();
        for (i, sample) in output.iter_mut().enumerate() {
            *sample = (samples[i] * self.window[i] + self.overlap[i]) * inverse;
            self.overlap[i] = samples[HOP + i] * self.window[HOP + i];
        }
        Ok(())
    }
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
        for _ in 0..=DELAY_HOPS {
            model.process(&[0.01; HOP], &mut output)?;
        }
        assert!(output.iter().all(|sample| sample.is_finite()));
        assert!(output.iter().any(|sample| *sample != 0.0));
    }
    Ok(())
}
