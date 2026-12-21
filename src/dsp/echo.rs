use std::{ffi::c_void, ptr::NonNull};

use anyhow::{Context, Result, ensure};

use super::{Frame, HOP};

const BLOCK: usize = 128;
// 480-sample frames leave 96, 64, 32, or 0 samples waiting for the next block.
// Queue only the maximum remainder to deliver exactly one frame per call.
pub(crate) const AEC_DELAY: usize = 96;
const INPUT_CAPACITY: usize = HOP + AEC_DELAY;
const WEIGHT_COUNT: usize = 2742;
const WEIGHT_BYTES: usize = WEIGHT_COUNT * size_of::<f32>();

unsafe extern "C" {
    fn noisetrim_localvqe_create(weights: *const f32, count: usize) -> *mut c_void;
    fn noisetrim_localvqe_destroy(engine: *mut c_void);
    fn noisetrim_localvqe_reset(engine: *mut c_void) -> i32;
    fn noisetrim_localvqe_process(
        engine: *mut c_void,
        microphone: *const f32,
        speaker: *const f32,
        samples: i32,
        output: *mut f32,
    ) -> i32;
}

#[cfg(native_localvqe_avx2)]
unsafe extern "C" {
    fn noisetrim_localvqe_avx2_create(weights: *const f32, count: usize) -> *mut c_void;
    fn noisetrim_localvqe_avx2_destroy(engine: *mut c_void);
    fn noisetrim_localvqe_avx2_reset(engine: *mut c_void) -> i32;
    fn noisetrim_localvqe_avx2_process(
        engine: *mut c_void,
        microphone: *const f32,
        speaker: *const f32,
        samples: i32,
        output: *mut f32,
    ) -> i32;
}

type Process = unsafe extern "C" fn(*mut c_void, *const f32, *const f32, i32, *mut f32) -> i32;

#[derive(Clone, Copy)]
struct Backend {
    create: unsafe extern "C" fn(*const f32, usize) -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    reset: unsafe extern "C" fn(*mut c_void) -> i32,
    process: Process,
}

const PORTABLE: Backend = Backend {
    create: noisetrim_localvqe_create,
    destroy: noisetrim_localvqe_destroy,
    reset: noisetrim_localvqe_reset,
    process: noisetrim_localvqe_process,
};

#[cfg(native_localvqe_avx2)]
const AVX2: Backend = Backend {
    create: noisetrim_localvqe_avx2_create,
    destroy: noisetrim_localvqe_avx2_destroy,
    reset: noisetrim_localvqe_avx2_reset,
    process: noisetrim_localvqe_avx2_process,
};

pub(crate) struct EchoCancellation {
    engine: NonNull<c_void>,
    backend: Backend,
    microphone: [f32; INPUT_CAPACITY],
    speaker: [f32; INPUT_CAPACITY],
    pending: usize,
    output_tail: [f32; AEC_DELAY],
}

impl EchoCancellation {
    pub(crate) fn new() -> Result<Self> {
        #[cfg(native_localvqe_avx2)]
        if std::is_x86_feature_detected!("avx2") {
            return Self::with_backend(AVX2);
        }
        Self::with_backend(PORTABLE)
    }

    fn with_backend(backend: Backend) -> Result<Self> {
        let weights = load_weights()?;
        // SAFETY: the selected backend supports this CPU. The constructor
        // copies the checked array into its context before returning.
        let engine = NonNull::new(unsafe { (backend.create)(weights.as_ptr(), weights.len()) })
            .context("Initialize LocalVQE echo cancellation")?;
        Ok(Self {
            engine,
            backend,
            microphone: [0.0; INPUT_CAPACITY],
            speaker: [0.0; INPUT_CAPACITY],
            pending: 0,
            output_tail: [0.0; AEC_DELAY],
        })
    }

    pub(crate) fn reset_reference(&mut self) -> Result<()> {
        // SAFETY: the context is live and exclusively borrowed.
        let status = unsafe { (self.backend.reset)(self.engine.as_ptr()) };
        ensure!(status == 0, "Reset LocalVQE reference alignment");
        self.speaker[..self.pending].fill(0.0);
        Ok(())
    }

    pub(crate) fn process(&mut self, reference: &Frame, mic: &Frame) -> Result<Frame> {
        let available = self.pending + HOP;
        let complete = available / BLOCK * BLOCK;
        self.microphone[self.pending..available].copy_from_slice(mic);
        self.speaker[self.pending..available].copy_from_slice(reference);
        let mut residual = [0.0; INPUT_CAPACITY];
        // SAFETY: the context is live and exclusively borrowed. The three
        // buffers are distinct and sized for all complete 48 kHz blocks.
        let status = unsafe {
            (self.backend.process)(
                self.engine.as_ptr(),
                self.microphone.as_ptr(),
                self.speaker.as_ptr(),
                complete as i32,
                residual.as_mut_ptr(),
            )
        };
        ensure!(
            status == 0 && residual[..complete].iter().all(|sample| sample.is_finite()),
            "LocalVQE could not process the microphone frame"
        );

        // Waiting input and the processed tail together account for the fixed delay.
        let queued = AEC_DELAY - self.pending;
        let used = HOP - queued;
        let mut output = [0.0; HOP];
        output[..queued].copy_from_slice(&self.output_tail[..queued]);
        output[queued..].copy_from_slice(&residual[..used]);
        self.output_tail[..complete - used].copy_from_slice(&residual[used..complete]);

        self.microphone.copy_within(complete..available, 0);
        self.speaker.copy_within(complete..available, 0);
        self.pending = available - complete;
        Ok(output)
    }
}

impl Drop for EchoCancellation {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the context and frees it once.
        unsafe { (self.backend.destroy)(self.engine.as_ptr()) };
    }
}

fn load_weights() -> Result<[f32; WEIGHT_COUNT]> {
    #[cfg(noisetrim_external_models)]
    let bytes = read_packaged_weights(super::open_model_resource("localvqe-weights.f32")?)?;
    #[cfg(not(noisetrim_external_models))]
    let bytes: &[u8; WEIGHT_BYTES] = include_bytes!("localvqe/weights.f32");

    let words = bytes.as_chunks::<{ size_of::<f32>() }>().0;
    Ok(std::array::from_fn(|i| f32::from_le_bytes(words[i])))
}

#[cfg(noisetrim_external_models)]
fn read_packaged_weights(mut reader: impl std::io::Read) -> Result<[u8; WEIGHT_BYTES]> {
    use ring::digest::{SHA256, digest};

    const EXPECTED_DIGEST: [u8; 32] = [
        0x52, 0x12, 0x53, 0xfb, 0x44, 0x6f, 0x78, 0x70, 0x01, 0xf2, 0xd6, 0xc7, 0x53, 0x64, 0x22,
        0x3d, 0x6f, 0xad, 0x1d, 0x86, 0xbf, 0x66, 0x27, 0x2a, 0xfa, 0xa1, 0x88, 0xbf, 0x91, 0xf5,
        0x2f, 0x64,
    ];
    let mut bytes = [0; WEIGHT_BYTES];
    reader
        .read_exact(&mut bytes)
        .context("Read LocalVQE weights")?;
    ensure!(
        reader.read(&mut [0])? == 0,
        "Invalid LocalVQE weight length"
    );
    ensure!(
        digest(&SHA256, &bytes).as_ref() == EXPECTED_DIGEST,
        "LocalVQE weights do not match this build"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::{f64::consts::TAU, io::Cursor};

    use super::*;
    use crate::dsp::{Delay, EchoFrame, Params, Pipeline, RATE, rms};

    #[cfg(noisetrim_external_models)]
    #[test]
    fn packaged_weights_reject_truncation_and_changed_bytes() -> Result<()> {
        let file = super::super::open_model_resource("localvqe-weights.f32")?;
        let mut bytes = read_packaged_weights(file)?;
        assert!(read_packaged_weights(&bytes[..WEIGHT_BYTES - 1]).is_err());
        bytes[0] ^= 1;
        assert!(read_packaged_weights(bytes.as_slice()).is_err());
        Ok(())
    }

    #[cfg(native_localvqe_avx2)]
    #[test]
    fn avx2_matches_portable_through_reference_changes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        let reference = speech(
            include_bytes!("../../tests/fixtures/voicebank/clean/p226_004.wav"),
            -18.0,
        );
        let mut portable = EchoCancellation::with_backend(PORTABLE).unwrap();
        let mut accelerated = EchoCancellation::with_backend(AVX2).unwrap();
        for hop in 0..250 {
            let at = hop * HOP;
            let speaker = std::array::from_fn(|i| {
                if (100..130).contains(&hop) {
                    0.0
                } else {
                    reference[(at + i) % reference.len()]
                }
            });
            let mic = std::array::from_fn(|i| {
                0.35 * reference[(at + i + reference.len() - 1500) % reference.len()]
            });
            let expected = portable.process(&speaker, &mic).unwrap().map(f32::to_bits);
            let actual = accelerated
                .process(&speaker, &mic)
                .unwrap()
                .map(f32::to_bits);
            assert_eq!(actual, expected, "Output mismatch on frame {hop}");
        }
    }

    #[test]
    fn silent_reference_preserves_full_band_at_fixed_latency() {
        let microphone: Vec<_> = (0..16 * HOP)
            .map(|i| (0.25 * (TAU * 10_000.0 * i as f64 / RATE as f64).sin()) as f32)
            .collect();
        let params = Params {
            high_pass: false,
            denoise: false,
            ..Params::default()
        };
        let mut pipeline = Pipeline::with_denoiser(params, None);
        let mut aec = EchoCancellation::new().unwrap();
        let mut alignment = Delay::new(AEC_DELAY);
        let mut output = Vec::new();
        for frame in microphone.as_chunks::<HOP>().0 {
            let (processed, levels) = pipeline
                .process_frame(frame, params, true, |capture| {
                    Some(EchoFrame {
                        input: alignment.push(*capture),
                        output: aec.process(&[0.0; HOP], capture).unwrap(),
                    })
                })
                .unwrap();
            assert_eq!(levels.stages[0], [rms(&processed); 2]);
            output.extend(processed);
        }
        let delay = AEC_DELAY;
        assert!(output[..delay].iter().all(|sample| *sample == 0.0));
        assert_eq!(output[delay..], microphone[..microphone.len() - delay]);
    }

    #[test]
    fn cancels_speaker_echo_above_eight_kilohertz() {
        let mut aec = EchoCancellation::new().unwrap();
        let mut seed = 0x4ab3_70d9_u32;
        let mut history = [0.0; 3];
        let reference: Vec<f32> = (0..4 * RATE)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let x = 0.20 * (seed as i32 as f32 / i32::MAX as f32);
                // A third difference concentrates this reproducible signal
                // above 8 kHz without introducing a periodic echo path.
                let y = (x - 3.0 * history[0] + 3.0 * history[1] - history[2]) / 8.0;
                history = [x, history[0], history[1]];
                y
            })
            .collect();
        let capture: Vec<_> = (0..reference.len())
            .map(|i| i.checked_sub(2016).map_or(0.0, |j| 0.35 * reference[j]))
            .collect();
        let mut output = Vec::with_capacity(capture.len());
        for (reference, capture) in reference
            .as_chunks::<HOP>()
            .0
            .iter()
            .zip(capture.as_chunks::<HOP>().0)
        {
            output.extend(aec.process(reference, capture).unwrap());
        }

        let start = 2 * RATE;
        let stop = 3 * RATE;
        let original = power(&capture[start..stop]);
        let residual = power(&output[start + AEC_DELAY..stop + AEC_DELAY]);
        assert!(
            residual < 0.1 * original,
            "Treble echo energy ratio: {}",
            residual / original
        );
    }

    fn power(samples: &[f32]) -> f64 {
        samples
            .iter()
            .map(|&sample| f64::from(sample).powi(2))
            .sum()
    }

    fn speech(bytes: &[u8], dbfs: f64) -> Vec<f32> {
        let mut samples: Vec<_> = hound::WavReader::new(Cursor::new(bytes))
            .unwrap()
            .into_samples::<i16>()
            .map(|sample| f32::from(sample.unwrap()) / 32768.0)
            .collect();
        let rms = (power(&samples) / samples.len() as f64).sqrt();
        let gain = (10.0_f64.powf(dbfs / 20.0) / rms) as f32;
        samples.iter_mut().for_each(|sample| *sample *= gain);
        samples
    }

    #[test]
    fn reduces_echo_without_erasing_quiet_overlapping_speech() {
        let local = speech(
            include_bytes!("../../tests/fixtures/voicebank/clean/p257_009.wav"),
            -40.0,
        );
        let far = speech(
            include_bytes!("../../tests/fixtures/voicebank/clean/p226_004.wav"),
            -16.0,
        );
        let params = Params {
            high_pass: false,
            denoise: false,
            ..Params::default()
        };
        let mut pipeline = Pipeline::with_denoiser(params, None);
        let mut aec = EchoCancellation::new().unwrap();
        let mut alignment = Delay::new(AEC_DELAY);
        let len = 11 * RATE;
        let reference: Vec<_> = (0..len)
            .map(|i| {
                if i < 10 * RATE {
                    far[i % far.len()]
                } else {
                    0.0
                }
            })
            .collect();
        let voice: Vec<_> = (0..len)
            .map(|i| {
                i.checked_sub(6 * RATE)
                    .map_or(0.0, |j| local[j % local.len()])
            })
            .collect();
        let treble: Vec<_> = (0..len)
            .map(|i| {
                if i < 6 * RATE {
                    0.0
                } else {
                    (0.015 * (TAU * 10_000.0 * i as f64 / RATE as f64).sin()) as f32
                }
            })
            .collect();
        let mut capture = Vec::with_capacity(len);
        let mut output = Vec::with_capacity(len);
        let mut metered_echo_reduction = false;
        for (hop, far) in reference.as_chunks::<HOP>().0.iter().enumerate() {
            let microphone = std::array::from_fn(|i| {
                let i = hop * HOP + i;
                let echo = i.checked_sub(2016).map_or(0.0, |j| reference[j] * 0.28)
                    + i.checked_sub(2736).map_or(0.0, |j| reference[j] * 0.1);
                voice[i] + treble[i] + echo
            });
            capture.extend(microphone);
            // After playback stops, allow both the alignment and the learned echo tail to clear.
            let after_tail = hop >= 10 * RATE / HOP + 90;
            let measure = (4 * RATE / HOP..6 * RATE / HOP).contains(&hop) || after_tail;
            let (processed, levels) = pipeline
                .process_frame(&microphone, params, measure, |capture| {
                    Some(EchoFrame {
                        input: alignment.push(*capture),
                        output: aec.process(far, capture).unwrap(),
                    })
                })
                .unwrap();
            if measure {
                let at = (hop + 1) * HOP - AEC_DELAY;
                let [input_db, output_db] = levels.stages[0];
                assert_eq!(input_db, rms(&capture[at - HOP..at]));
                assert_eq!(output_db, rms(&processed));
                if after_tail {
                    assert_eq!(input_db, output_db);
                } else {
                    metered_echo_reduction |= input_db - output_db > 8.0;
                }
            }
            output.extend(processed);
        }
        let delay = AEC_DELAY;
        let echo_loss = 10.0
            * (power(&capture[4 * RATE..6 * RATE])
                / power(&output[4 * RATE + delay..6 * RATE + delay]))
            .log10();
        let cleaned = &output[7 * RATE + delay..10 * RATE + delay];
        let projected_gain = |original: &[f32]| {
            let projection: f64 = original
                .iter()
                .zip(cleaned)
                .map(|(&dry, &wet)| f64::from(dry) * f64::from(wet))
                .sum();
            20.0 * (projection / power(original)).abs().log10()
        };
        let voice_gain = projected_gain(&voice[7 * RATE..10 * RATE]);
        let treble_gain = projected_gain(&treble[7 * RATE..10 * RATE]);
        eprintln!(
            "LocalVQE 2.7K: {echo_loss:.1} dB echo reduction, {voice_gain:+.2} dB speech gain, {treble_gain:+.2} dB at 10 kHz"
        );
        assert!(echo_loss > 8.0);
        assert!(metered_echo_reduction);
        assert!(voice_gain > -3.0);
        assert!(treble_gain.abs() < 0.1);
    }
}
