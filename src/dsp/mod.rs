pub mod butterworth;
mod dpdfnet;
pub(crate) mod echo;
mod output_gain;

use anyhow::Result;
use serde::{Deserialize, Deserializer, Serialize};

use self::{butterworth::HighPass, output_gain::OutputGain};
pub(crate) use dpdfnet::Denoiser;

pub const RATE: usize = 48_000;
pub const HOP: usize = 480;
pub(crate) const MAX_ECHO_HOLD: usize = RATE * 65 / 1000;
pub const DELAY_SAMPLES: usize = dpdfnet::DELAY_HOPS * HOP;
pub const FLOOR_DB: f32 = -100.0;
pub const FULL_ATTENUATION_DB: i32 = 100;
pub const MIN_OUTPUT_GAIN_DB: i32 = -24;
pub const MAX_OUTPUT_GAIN_DB: i32 = 24;
const DENOISER_RESTART_HOPS: usize = 12;
pub type Frame = [f32; HOP];

#[cfg(noisetrim_external_models)]
fn model_resources() -> Result<std::path::PathBuf> {
    use anyhow::Context;

    let exe = std::env::current_exe().context("Find the NoiseTrim executable")?;
    Ok(exe
        .parent()
        .context("Find the NoiseTrim folder")?
        .join("resources"))
}

/// Migrate the portable package once the Windows instance lock is held.
#[cfg(noisetrim_external_models)]
pub fn prepare_model_resources() -> Result<()> {
    echo::migrate_weights(&model_resources()?)
}

#[cfg(noisetrim_external_models)]
fn open_model_resource(name: &str) -> Result<std::fs::File> {
    use anyhow::Context;

    let path = model_resources()?.join(name);
    std::fs::File::open(&path).with_context(|| format!("Open model resource {}", path.display()))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    pub echo_cancel: bool,
    pub high_pass: bool,
    pub cutoff: f32,
    pub denoise: bool,
    #[serde(deserialize_with = "deserialize_decibels::<_, FULL_ATTENUATION_DB>")]
    pub attenuation: i32,
    #[serde(deserialize_with = "deserialize_decibels::<_, 0>")]
    pub output_gain_db: i32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            echo_cancel: false,
            high_pass: true,
            cutoff: 80.0,
            denoise: true,
            attenuation: FULL_ATTENUATION_DB,
            output_gain_db: 0,
        }
    }
}

impl Params {
    pub(crate) fn denoise_enabled(self) -> bool {
        self.denoise && self.attenuation > 0
    }

    pub fn sanitized(mut self) -> Self {
        let defaults = Self::default();
        self.cutoff = finite_or(self.cutoff, defaults.cutoff).clamp(40.0, 200.0);
        self.attenuation = self.attenuation.clamp(0, FULL_ATTENUATION_DB);
        self.output_gain_db = self
            .output_gain_db
            .clamp(MIN_OUTPUT_GAIN_DB, MAX_OUTPUT_GAIN_DB);
        self
    }
}

fn deserialize_decibels<'de, D: Deserializer<'de>, const DEFAULT: i32>(
    deserializer: D,
) -> Result<i32, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum SavedDecibels {
        Integer(i32),
        Legacy(f64),
    }

    Ok(match SavedDecibels::deserialize(deserializer)? {
        SavedDecibels::Integer(db) => db,
        SavedDecibels::Legacy(db) if db.is_finite() => db.round() as i32,
        SavedDecibels::Legacy(_) => DEFAULT,
    })
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[derive(Clone, Copy)]
pub struct Levels {
    /// Input/output RMS for echo cancellation and denoising, in dBFS.
    pub stages: [[f32; 2]; 2],
}

impl Default for Levels {
    fn default() -> Self {
        Self {
            stages: [[FLOOR_DB; 2]; 2],
        }
    }
}

pub(crate) struct EchoFrame {
    /// The delay-matched microphone frame before echo subtraction.
    pub(crate) input: Frame,
    pub(crate) output: Frame,
    pub(crate) hint: Option<echo::Speech>,
    pub(crate) alignment: usize,
    /// Keep a late but active monitor inside the denoiser's existing
    /// context even while its speakers are muted. This protects the
    /// first returning echo without delaying the standalone AEC tap.
    pub(crate) pending: usize,
}

/// DPDFNet normally buffers four more spectra and one synthesis hop.
/// Use that time for late playback before adding any extra delay.
pub(crate) fn denoiser_delay(alignment: usize) -> usize {
    DELAY_SAMPLES.saturating_sub(alignment)
}

pub fn rms(samples: &[f32]) -> f32 {
    db_from_power(mean_power(samples))
}

fn mean_power(samples: &[f32]) -> f32 {
    samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32
}

pub fn db_from_power(power: f32) -> f32 {
    (10.0 * power.max(f32::MIN_POSITIVE).log10()).clamp(FLOOR_DB, 0.0)
}

#[derive(Clone)]
pub(crate) struct Delay {
    samples: Vec<f32>,
    next: usize,
}

impl Delay {
    pub(crate) fn new(samples: usize) -> Self {
        assert!(samples > 0);
        Self {
            samples: vec![0.0; samples],
            next: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.samples.fill(0.);
        self.next = 0;
    }

    /// Read a past block without advancing the write position. Both ends of
    /// a delay change must refer to the same point on the microphone clock.
    pub(crate) fn tap(&self, delay: usize, current: &Frame) -> Frame {
        let len = self.samples.len();
        assert!(delay <= len);
        if delay == 0 {
            return *current;
        }
        let start = (self.next + len - delay) % len;
        let stored = delay.min(HOP);
        let first = stored.min(len - start);
        let mut frame = [0.; HOP];
        frame[..first].copy_from_slice(&self.samples[start..start + first]);
        frame[first..stored].copy_from_slice(&self.samples[..stored - first]);
        frame[stored..].copy_from_slice(&current[..HOP - stored]);
        frame
    }

    /// Use the same change of tap for both the microphone and the clean
    /// speech track used to supervise it in offline training.
    pub(crate) fn advance(&mut self, input: &Frame, previous: usize, delay: usize) -> Frame {
        let mut frame = self.tap(delay, input);
        if delay != previous {
            blend(&self.tap(previous, input), &mut frame, &mut 0., 1.);
        }
        self.push(*input);
        frame
    }

    pub(crate) fn push(&mut self, mut input: Frame) -> Frame {
        let delay = self.samples.len();
        if delay < HOP {
            input.rotate_right(delay);
            input[..delay].swap_with_slice(&mut self.samples);
            return input;
        }
        let first = HOP.min(delay - self.next);
        let (head, tail) = input.split_at_mut(first);
        head.swap_with_slice(&mut self.samples[self.next..self.next + first]);
        tail.swap_with_slice(&mut self.samples[..tail.len()]);
        self.next = (self.next + HOP) % delay;
        input
    }
}

#[derive(Clone)]
pub struct Pipeline {
    high_pass: HighPass,
    high_pass_mix: f32,
    history: dpdfnet::History,
    echo_delay: usize,
    denoiser: Option<Box<Denoiser>>,
    denoiser_mix: f32,
    denoiser_delay_mix: f32,
    denoiser_warmup: usize,
    output_gain: OutputGain,
}

impl Pipeline {
    /// Prepare a pipeline with the model ready for its first frame.
    pub fn new(params: Params) -> Result<Self> {
        Ok(Self::with_denoiser(
            params,
            Some(Box::new(Denoiser::new()?)),
        ))
    }

    pub(crate) fn with_denoiser(params: Params, denoiser: Option<Box<Denoiser>>) -> Self {
        let params = params.sanitized();
        let denoise = params.denoise_enabled() && denoiser.is_some();
        Self {
            high_pass: HighPass::new(params.cutoff),
            high_pass_mix: f32::from(params.high_pass),
            history: dpdfnet::History::new(),
            echo_delay: 0,
            denoiser,
            denoiser_mix: 0.0,
            denoiser_delay_mix: f32::from(denoise),
            denoiser_warmup: dpdfnet::DELAY_HOPS,
            output_gain: OutputGain::new(params.output_gain_db),
        }
    }

    #[cfg(test)]
    pub(crate) fn spectrum_trace(&mut self) -> &mut Option<dpdfnet::Trace> {
        &mut self.denoiser.as_mut().unwrap().trace
    }

    #[cfg(test)]
    pub(crate) fn set_recovery_weights(&mut self, weights: &[u8]) -> Result<()> {
        self.denoiser
            .as_mut()
            .expect("offline denoiser")
            .set_recovery_weights(weights)
    }

    pub(crate) fn set_denoiser(&mut self, denoiser: Box<Denoiser>) {
        self.denoiser = Some(denoiser);
    }

    /// Drop buffered audio after a long capture interruption without
    /// rebuilding the model or changing the user's controls.
    pub(crate) fn clear_history(&mut self) {
        self.high_pass.clear();
        self.history.clear();
        self.echo_delay = 0;
        if let Some(model) = &mut self.denoiser {
            model.reset();
        }
        self.denoiser_mix = 0.;
        self.denoiser_warmup = dpdfnet::DELAY_HOPS;
        self.output_gain.clear();
    }

    /// Steady-state DPDFNet delay for the most recently applied settings.
    pub fn delay_samples(&self) -> usize {
        if self.denoiser_delay_mix > 0.0 {
            DELAY_SAMPLES
        } else {
            0
        }
    }

    /// Extra buffering at the output, after sharing DPDFNet's delay.
    pub(crate) fn echo_delay_samples(&self) -> usize {
        self.echo_delay
    }

    pub fn process(&mut self, raw: &Frame, params: Params) -> Result<(Frame, Levels)> {
        self.process_frame(raw, params, true, |_| None)
    }

    pub(crate) fn process_frame(
        &mut self,
        raw: &Frame,
        params: Params,
        measure: bool,
        cancel_echo: impl FnOnce(&Frame) -> Option<EchoFrame>,
    ) -> Result<(Frame, Levels)> {
        let params = params.sanitized();
        let mut filtered = *raw;
        self.high_pass.set_cutoff(params.cutoff);
        self.high_pass.process(&mut filtered);
        blend(
            raw,
            &mut filtered,
            &mut self.high_pass_mix,
            f32::from(params.high_pass),
        );

        let canceled = cancel_echo(&filtered);
        let cleaned = canceled.as_ref().map_or(&filtered, |frame| &frame.output);
        let alignment = canceled.as_ref().map_or(0, |f| f.pending);
        self.history.push(&filtered, canceled.as_ref());
        let dry = *self.history.cleaned(alignment + denoiser_delay(alignment));
        let mut denoised = dry;
        let denoise = params.denoise_enabled() && self.denoiser.is_some();
        if (denoise || self.denoiser_mix > 0.0)
            && let Some(denoiser) = &mut self.denoiser
        {
            if self.denoiser_warmup == DENOISER_RESTART_HOPS {
                denoiser.reset();
            }
            denoiser.process(&self.history, alignment, &mut denoised)?;
            let target = if !denoise || self.denoiser_warmup != 0 {
                0.0
            } else if params.attenuation == FULL_ATTENUATION_DB {
                1.0
            } else {
                1.0 - 10.0_f32.powf(-(params.attenuation as f32) / 20.0)
            };
            blend(&dry, &mut denoised, &mut self.denoiser_mix, target);
            self.denoiser_warmup = self.denoiser_warmup.saturating_sub(1);
        } else {
            self.denoiser_warmup = DENOISER_RESTART_HOPS;
        }

        let target_delay_mix = f32::from(denoise);
        let mut meter_delay_mix = self.denoiser_delay_mix;
        blend(
            cleaned,
            &mut denoised,
            &mut self.denoiser_delay_mix,
            target_delay_mix,
        );
        // The active tap can be dry while the history still tracks an
        // old speaker path. Report the output delay for the new settings.
        self.echo_delay = canceled.as_ref().map_or(0, |frame| {
            frame.alignment.saturating_sub(self.delay_samples())
        });
        let output = self.output_gain.apply(denoised, params.output_gain_db);

        let levels = if measure {
            let echo_levels = if let Some(frame) = &canceled {
                [rms(&frame.input), rms(&frame.output)]
            } else {
                [rms(&filtered); 2]
            };
            let mut bypass = dry;
            blend(cleaned, &mut bypass, &mut meter_delay_mix, target_delay_mix);
            Levels {
                stages: [echo_levels, [rms(&bypass), rms(&denoised)]],
            }
        } else {
            Levels::default()
        };
        Ok((output, levels))
    }
}

/// Fade over one hop, or take the settled path without per-sample gain math.
pub(crate) fn blend(dry: &Frame, wet: &mut Frame, mix: &mut f32, target: f32) {
    if *mix != target {
        let start = *mix;
        let step = (target - start) / HOP as f32;
        for (i, (&x, y)) in dry.iter().zip(wet.iter_mut()).enumerate() {
            *y = x + (start + (i + 1) as f32 * step) * (*y - x);
        }
        *mix = target;
    } else if target == 0.0 {
        *wet = *dry;
    } else if target < 1.0 {
        for (&x, y) in dry.iter().zip(wet) {
            *y = x + (*y - x) * target;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_meter_counts_only_extra_output_buffering() -> Result<()> {
        let frame = [0.; HOP];
        let mut path = Pipeline::new(Params::default())?;
        for (denoise, held, pending, extra) in [
            (true, 0, 0, 0),
            (true, 0, DELAY_SAMPLES, 0),
            (true, DELAY_SAMPLES, DELAY_SAMPLES, 0),
            (true, DELAY_SAMPLES + 1, DELAY_SAMPLES + 1, 1),
            (
                true,
                MAX_ECHO_HOLD,
                MAX_ECHO_HOLD,
                MAX_ECHO_HOLD - DELAY_SAMPLES,
            ),
            (false, HOP + 7, HOP + 7, HOP + 7),
            (false, 0, HOP, 0),
        ] {
            let params = Params {
                echo_cancel: true,
                denoise,
                ..Params::default()
            };
            path.process_frame(&frame, params, false, |_| {
                Some(EchoFrame {
                    input: frame,
                    output: frame,
                    alignment: held,
                    pending,
                    hint: None,
                })
            })?;
            assert_eq!(path.echo_delay_samples(), extra);
        }
        path.clear_history();
        assert_eq!(path.echo_delay_samples(), 0);
        Ok(())
    }

    #[test]
    fn clearing_history_after_a_stall_matches_a_fresh_capture() -> Result<()> {
        let params = Params {
            attenuation: 12,
            output_gain_db: 12,
            ..Params::default()
        };
        let mut fresh = Pipeline::new(params)?;
        let mut resumed = fresh.clone();
        let loud = std::array::from_fn(|i| (i as f32 * 0.13).sin());
        for _ in 0..20 {
            resumed.process(&loud, params)?;
        }
        let silence = [0.; HOP];
        let stale = resumed.clone().process(&silence, params)?.0;
        assert!(stale.iter().any(|v| v.abs() > 0.01));
        resumed.clear_history();
        for i in 0..15 {
            let input = if i < 6 {
                silence
            } else {
                loud.map(|x| x * 0.001)
            };
            assert_eq!(
                resumed.process(&input, params)?.0,
                fresh.process(&input, params)?.0
            );
        }
        Ok(())
    }

    #[test]
    fn echo_canceller_receives_high_pass_filtered_capture() {
        let params = Params {
            echo_cancel: true,
            denoise: false,
            ..Params::default()
        };
        let mut pipeline = Pipeline::new(params).unwrap();
        let raw: Frame = std::array::from_fn(|i| {
            0.2 + 0.01 * (std::f32::consts::TAU * 1_000.0 * i as f32 / RATE as f32).sin()
        });
        for _ in 0..20 {
            pipeline.process(&raw, params).unwrap();
        }

        let mut expected = [0.0; HOP];
        let mut echo_input_db = 0.0;
        let (output, levels) = pipeline
            .process_frame(&raw, params, true, |filtered| {
                echo_input_db = rms(filtered);
                expected = filtered.map(|sample| sample * 0.5);
                Some(EchoFrame {
                    pending: 0,
                    alignment: 0,
                    hint: None,
                    input: *filtered,
                    output: expected,
                })
            })
            .unwrap();
        assert!(echo_input_db < rms(&raw) - 20.0);
        assert_eq!(output, expected);
        assert_eq!(levels.stages[0], [echo_input_db, rms(&expected)]);
        assert_eq!(levels.stages[1], [rms(&expected); 2]);
    }
}
