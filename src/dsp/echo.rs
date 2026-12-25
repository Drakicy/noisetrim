//! Full-band, streaming echo control. After the packet clock has aligned the
//! two streams, find the acoustic delay, subtract the linear echo, then
//! suppress the residual. DPDFNet stays downstream of this entire stage.
mod align;
mod fft;
mod filter;
mod mask;
mod recovery;
pub(super) use recovery::Recovery;
#[cfg(test)]
mod training;
use super::{Delay, Frame, HOP};
use align::Aligner;
use anyhow::Result;
use fft::Fft;
use filter::Filter;
use mask::{CENTER, Mask};
use realfft::num_complex::Complex32;

const BINS: usize = HOP + 1;
type Spectrum = [Complex32; BINS];
const EDGE: usize = 96;
const LEFT: usize = HOP - EDGE;

#[cfg(any(test, noisetrim_external_models))]
const WEIGHTS_FILE: &str = "echo-weights.f32";

// Updaters through 1.4.0 extract a fixed list of filenames. Their one-time
// upgrade ZIP supplies the current model under the name they understand.
#[cfg(any(test, noisetrim_external_models))]
pub(super) fn migrate_weights(dir: &std::path::Path) -> Result<()> {
    use ring::digest::{SHA256, digest};
    use std::{fs, io::ErrorKind};

    let legacy = dir.join("localvqe-weights.f32");
    let meta = match legacy.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        result => result?,
    };
    if !meta.is_file() || !dir.symlink_metadata()?.is_dir() {
        return Ok(());
    }

    let current = dir.join(WEIGHTS_FILE);
    let can_move = mask::read_packaged_weights(fs::File::open(&legacy)?).is_ok();
    match current.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if can_move {
                fs::rename(legacy, current)?;
            }
        }
        Err(e) => return Err(e.into()),
        // A manual extraction over an older installation can leave both
        // files. Only remove known NoiseTrim data beside a verified model.
        Ok(file) if file.is_file() => {
            const OLD_DIGEST: [u8; 32] = [
                0x52, 0x12, 0x53, 0xfb, 0x44, 0x6f, 0x78, 0x70, 0x01, 0xf2, 0xd6, 0xc7, 0x53, 0x64,
                0x22, 0x3d, 0x6f, 0xad, 0x1d, 0x86, 0xbf, 0x66, 0x27, 0x2a, 0xfa, 0xa1, 0x88, 0xbf,
                0x91, 0xf5, 0x2f, 0x64,
            ];
            let known = can_move
                || (meta.len() == 10_968
                    && digest(&SHA256, &fs::read(&legacy)?).as_ref() == OLD_DIGEST);
            if known && mask::read_packaged_weights(fs::File::open(current)?).is_ok() {
                fs::remove_file(legacy)?;
            }
        }
        Ok(_) => {}
    }
    Ok(())
}

/// Information from the active AEC mask, time-aligned to the denoiser input.
#[derive(Clone, Copy)]
pub(crate) struct Speech {
    pub(super) probability: f32,
    pub(super) quality: f32,
    pub(super) gains: [f32; 48],
}

struct Analysis {
    features: mask::Features,
    estimate: Spectrum,
    residual: Spectrum,
}

/// Continuity of the loudspeaker reference at a microphone boundary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ReferenceChange {
    Continuous,
    Recheck,
    Restart,
}

pub(crate) struct EchoCancellation {
    align: Aligner,
    filter: Filter,
    fft: Fft,
    mask: Mask,
    previous: [Frame; 3],
    window: [f32; HOP * 2],
    direct: Delay,
    correction: [f32; BINS],
    applying_mask: bool,
    gains: [f32; 48],
}
impl EchoCancellation {
    pub(crate) fn new() -> Result<Self> {
        use std::f32::consts::FRAC_PI_2;
        let window = std::array::from_fn(|i| {
            if i < LEFT {
                (FRAC_PI_2 * (i as f32 + 0.5) / LEFT as f32).sin()
            } else if i < HOP + LEFT {
                1.
            } else {
                (FRAC_PI_2 * ((i - HOP - LEFT) as f32 + 0.5) / EDGE as f32).cos()
            }
        });
        Ok(Self {
            align: Aligner::new(),
            filter: Filter::new(),
            fft: Fft::new(2 * HOP),
            mask: Mask::new()?,
            previous: [[0.; HOP]; 3],
            window,
            direct: Delay::new(HOP / 2),
            correction: [0.; BINS],
            applying_mask: false,
            gains: [0.; 48],
        })
    }

    fn reset_filter(&mut self) {
        self.filter.clear();
        self.clear_analysis();
    }

    fn clear_analysis(&mut self) {
        self.mask.reset();
        self.direct.clear();
        self.previous.fill([0.; HOP]);
        self.correction.fill(0.);
        self.applying_mask = false;
    }

    fn release(&mut self, output: Frame) -> Frame {
        self.applying_mask = false;
        output
    }

    pub(crate) fn idle(&self, bypassing: bool) -> bool {
        self.align
            .idle(bypassing, self.filter.suspended, self.filter.quality)
    }

    pub(crate) fn speech(&self) -> Option<Speech> {
        (self.applying_mask && self.filter.trusted).then_some(Speech {
            probability: self.mask.activity,
            quality: self.filter.quality,
            gains: self.gains,
        })
    }

    /// Choose the starting tap for the next observation. A real device
    /// change or a long gap must start without any learned echo path.
    pub(crate) fn reanchor(
        &mut self,
        change: ReferenceChange,
        age: usize,
        held: usize,
        bypass: bool,
    ) -> usize {
        match change {
            ReferenceChange::Continuous => held,
            ReferenceChange::Recheck
                if !bypass
                    && self.filter.trusted
                    && !self.filter.suspended
                    && self.align.corroborated =>
            {
                let hold = self.align.hold(age, held, true);
                // Discard both timelines and suspend the old filter until
                // new input shows that it still reduces echo.
                self.capture_gap();
                hold
            }
            _ => {
                self.align.clear();
                self.reset_filter();
                0
            }
        }
    }

    pub(crate) fn capture_gap(&mut self) {
        self.align.capture_gap();
        self.filter.capture_gap();
        self.clear_analysis();
    }

    // Current microphone samples stay in the flat part of the window.
    // Taper 8 ms of history on the left and a 2 ms reflection of the
    // current block on the right. This exposes even a late consonant to
    // the mask without waiting for any sample from the next callback.
    fn spectrum(&mut self, history: &Frame, current: &Frame) -> Result<Spectrum> {
        for i in 0..LEFT {
            self.fft.time[i] = history[EDGE + i] * self.window[i];
        }
        self.fft.time[LEFT..LEFT + HOP].copy_from_slice(current);
        for i in 0..EDGE {
            self.fft.time[LEFT + HOP + i] = current[HOP - 1 - i] * self.window[LEFT + HOP + i];
        }
        self.fft.forward()?;
        Ok(self.fft.bins.as_ref().try_into().unwrap())
    }

    fn analyse(&mut self, channel: usize, current: &Frame) -> Result<Spectrum> {
        let history = std::mem::replace(&mut self.previous[channel], *current);
        self.spectrum(&history, current)
    }

    /// Observe the microphone at the playback instant, then select the
    /// most recent microphone block its measured acoustic path supports.
    pub(crate) fn track(
        &mut self,
        reference: &Frame,
        side: &Frame,
        synced_mic: &Frame,
        age: usize,
        held: usize,
    ) -> Result<([Frame; 2], usize, bool)> {
        if self.filter.suspended {
            self.align.suspend();
        }
        let jumped = self.align.track(synced_mic, reference, side)?;
        let hold = self.align.hold(age, held, jumped);
        let reset = jumped || hold != held;
        if reset {
            self.reset_filter();
        }
        Ok((self.align.aligned(age - hold), hold, reset))
    }

    fn analyze_frame(
        &mut self,
        render: &[Frame; 2],
        mic: &Frame,
    ) -> Result<(Frame, Option<Analysis>)> {
        let speech = self.speech().map_or(0., |hint| hint.probability);
        let estimate = self
            .filter
            .run(&mut self.fft, render, mic, &self.align, speech)?;
        let error = std::array::from_fn(|i| mic[i] - estimate[i]);
        let direct = self.direct.push(render[self.filter.dominant]);
        if self.filter.render_age > filter::PARTS {
            self.previous = [direct, estimate, error];
            self.mask.reset();
            return Ok((error, None));
        }
        let x = self.analyse(0, &direct)?;
        let y = self.analyse(1, &estimate)?;
        let e = self.analyse(2, &error)?;
        let features = self.mask.features(&x, &y, &e);
        Ok((
            error,
            Some(Analysis {
                features,
                estimate: y,
                residual: e,
            }),
        ))
    }

    #[cfg(test)]
    pub(crate) fn process(&mut self, reference: &Frame, mic: &Frame) -> Result<Frame> {
        let (render, _, _) = self.track(reference, &[0.; HOP], mic, 0, 0)?;
        self.cancel(&render, mic)
    }

    fn should_apply_mask(&self) -> bool {
        !self.filter.suspended && (self.filter.trusted || self.align.recent())
    }

    pub(crate) fn cancel(&mut self, reference: &[Frame; 2], mic: &Frame) -> Result<Frame> {
        let (mut output, analysis) = self.analyze_frame(reference, mic)?;
        let Some(Analysis {
            features,
            estimate: y,
            residual: e,
        }) = analysis
        else {
            return Ok(self.release(output));
        };
        let gains = self.mask.predict(&features);
        if !self.should_apply_mask() {
            return Ok(self.release(output));
        }
        // A weak linear prediction at high frequencies can make residual
        // playback look like a local consonant. Ease the mask and restore
        // full treble protection as soon as the speech head detects speech.
        let activity = self.mask.activity;
        let attenuation = 1. - 0.82 * (1. - activity / 0.12).max(0.).powi(2);
        let treble_protection = 1. - 0.94 * (1. - 5. * activity).max(0.);
        // The recurrent estimate can lag a sharp voice onset. Preserve a
        // fraction of a transient well above the peak of an established
        // speaker prediction. Never add back the predicted echo itself.
        let mut local_peak = 0_f32;
        if self.filter.trusted && self.filter.quality > 0.15 {
            let mut speaker_peak = 0_f32;
            for (&sample, &error) in mic.iter().zip(&output) {
                speaker_peak = speaker_peak.max((sample - error).abs());
                local_peak = local_peak.max(error.abs());
            }
            if speaker_peak > 0.001 {
                local_peak = ((local_peak / speaker_peak - 6.) / 6.).clamp(0., 1.);
            } else {
                local_peak = 0.;
            }
        }
        // A quiet loudspeaker can coincide with a prominent local
        // high-frequency component even as the speech estimate falls.
        // Compare with its own octave range, excluding the voice's bass.
        const TREBLE: usize = 160;
        let average =
            e[TREBLE..].iter().map(|x| x.norm_sqr()).sum::<f32>() / (BINS - TREBLE) as f32;
        let mut j = 0;
        let mut update = [0.; BINS];
        for (k, v) in update.iter_mut().enumerate() {
            while j + 1 < CENTER.len() && CENTER[j + 1] <= k as f32 {
                j += 1;
            }
            let mut gain = gains[j];
            if j + 1 < CENTER.len() {
                let t = ((k as f32 - CENTER[j]) / (CENTER[j + 1] - CENTER[j])).max(0.);
                gain += t * (gains[j + 1] - gain);
            }
            // Ease suppression continuously as the speech head becomes
            // confident. Keep strong evidence of echo suppressible even
            // during double-talk, where blanket gain floors leak playback.
            gain /= 1. - 0.44 * activity * (1. - gain);
            gain *= attenuation;
            // Preserve narrow near-end components that dominate their bins.
            let echo = y[k].norm_sqr();
            let residual = e[k].norm_sqr();
            let protect = if k >= TREBLE {
                // A narrow local peak must stand out from both the
                // predicted echo in this bin and the surrounding treble.
                let narrow = ((residual / (average + 1e-6) - 8.) / 12.).clamp(0., 1.);
                let dominance = residual / (echo + 1e-8);
                let local = if self.filter.trusted {
                    narrow * (0.01 * dominance).min(1.)
                } else {
                    0.
                };
                local.max(treble_protection * (0.1 * dominance).min(1.))
            } else {
                0.
            };
            *v = (gain - 1.) * (1. - protect.max(0.25 * local_peak));
        }
        // Both gains act on the same samples. Crossfade the first two
        // milliseconds to avoid clicks, never mixing in old audio.
        if self.applying_mask {
            for ((v, x), g) in self.fft.bins.iter_mut().zip(e).zip(self.correction) {
                *v = x * g;
            }
            self.fft.inverse()?;
            for (i, sample) in output[..EDGE].iter_mut().enumerate() {
                let w = self.window[HOP + LEFT + i];
                *sample += self.fft.time[LEFT + i] * w * w;
            }
        }
        for ((v, x), g) in self.fft.bins.iter_mut().zip(e).zip(update) {
            *v = x * g;
        }
        self.fft.inverse()?;
        for (i, sample) in output.iter_mut().enumerate() {
            let w = if i < EDGE {
                self.window[HOP + LEFT + i]
            } else {
                0.
            };
            *sample += self.fft.time[LEFT + i] * (1. - w * w);
        }
        self.correction = update;
        self.gains = gains;
        self.applying_mask = true;
        Ok(output)
    }
}
#[cfg(test)]
mod tests {
    use std::{f64::consts::TAU, io::Cursor};

    use super::*;
    use crate::dsp::{EchoFrame, Params, Pipeline, RATE, rms};

    #[test]
    fn short_clock_correction_rechecks_only_a_proven_filter() -> Result<()> {
        for (change, bypass, trusted, expected) in [
            (ReferenceChange::Recheck, false, true, true),
            (ReferenceChange::Recheck, true, true, false),
            (ReferenceChange::Recheck, false, false, false),
            (ReferenceChange::Restart, false, true, false),
        ] {
            let mut echo = EchoCancellation::new()?;
            echo.align.corroborated = true;
            echo.align.confidence = 0.9;
            echo.filter.suspended = false;
            echo.filter.trusted = trusted;
            echo.previous[1][12] = 0.5;
            echo.applying_mask = true;
            assert_eq!(
                echo.reanchor(ReferenceChange::Continuous, HOP, HOP, false),
                HOP
            );
            assert_eq!(echo.previous[1][12], 0.5);
            let held = echo.reanchor(change, 2 * HOP, HOP, bypass);
            assert_eq!(held, if expected { 2 * HOP } else { 0 });
            assert_eq!(echo.filter.trusted, expected);
            assert_eq!(echo.filter.suspended, expected);
            assert!(!echo.align.corroborated);
            assert!(echo.speech().is_none());
            assert!(echo.previous.iter().flatten().all(|&x| x == 0.));
        }
        Ok(())
    }

    #[test]
    fn upgrades_verified_echo_weights_and_cleans_only_known_duplicates() -> Result<()> {
        use std::fs;

        let dir = tempfile::tempdir()?;
        let legacy = dir.path().join("localvqe-weights.f32");
        let current = dir.path().join(WEIGHTS_FILE);
        let model = include_bytes!("echo/weights.f32");
        let migrate = || migrate_weights(dir.path());

        fs::write(&legacy, b"unrelated file")?;
        migrate()?;
        assert!(!current.exists());
        fs::write(&legacy, model)?;
        migrate()?;
        migrate()?;
        assert!(!legacy.exists());
        assert_eq!(fs::read(&current)?, model.as_slice());

        fs::write(&legacy, model)?;
        fs::write(&current, b"unverified")?;
        migrate()?;
        assert_eq!(fs::read(&current)?, b"unverified");
        assert!(legacy.exists());
        fs::write(&current, model)?;
        migrate()?;
        assert!(!legacy.exists());

        fs::write(&legacy, [7; 10_968])?;
        migrate()?;
        assert_eq!(fs::read(&legacy)?, [7; 10_968]);
        assert_eq!(fs::read(&current)?, model.as_slice());
        Ok(())
    }

    #[test]
    fn packaged_weights_reject_truncation_and_changed_bytes() -> Result<()> {
        #[cfg(noisetrim_external_models)]
        let file = super::super::open_model_resource(WEIGHTS_FILE)?;
        #[cfg(not(noisetrim_external_models))]
        let file = &include_bytes!("echo/weights.f32")[..];
        let mut bytes = mask::read_packaged_weights(file)?;
        assert!(mask::read_packaged_weights(&bytes[..bytes.len() - 1]).is_err());
        bytes[0] ^= 1;
        assert!(mask::read_packaged_weights(bytes.as_slice()).is_err());
        Ok(())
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
        let mut output = Vec::new();
        for frame in microphone.as_chunks::<HOP>().0 {
            let (processed, levels) = pipeline
                .process_frame(frame, params, true, |capture| {
                    Some(EchoFrame {
                        pending: 0,
                        alignment: 0,
                        hint: None,
                        input: *capture,
                        output: aec.process(&[0.0; HOP], capture).unwrap(),
                    })
                })
                .unwrap();
            assert_eq!(levels.stages[0], [rms(&processed); 2]);
            output.extend(processed);
        }
        assert_eq!(output, microphone);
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
        let residual = power(&output[start..stop]);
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
    fn headphones_after_loudspeaker_playback_release_the_microphone() -> Result<()> {
        let mut aec = EchoCancellation::new()?;
        let mut noise = 0x7d13_af18_u32;
        let mut sample = || {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            noise as i32 as f32 * 1.0e-10
        };
        let far: Vec<_> = (0..5 * RATE).map(|_| sample()).collect();
        let mut capture = Vec::new();
        let mut cleaned = Vec::new();
        for (i, render) in far.as_chunks::<HOP>().0.iter().enumerate() {
            let frame = std::array::from_fn(|k| {
                let t = i * HOP + k;
                if !(2 * RATE..4 * RATE).contains(&t) {
                    t.checked_sub(2400).map_or(0., |j| 0.4 * far[j])
                } else {
                    0.15 * sample()
                }
            });
            capture.extend(frame);
            cleaned.extend(aec.process(render, &frame)?);
        }
        let energy = |start, stop| power(&cleaned[start..stop]) / power(&capture[start..stop]);
        assert!(energy(RATE, 2 * RATE) < 0.1);
        assert_eq!(&cleaned[3 * RATE..4 * RATE], &capture[3 * RATE..4 * RATE]);
        assert!(energy(9 * RATE / 2, 5 * RATE) < 0.1);
        Ok(())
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
                        pending: 0,
                        alignment: 0,
                        hint: None,
                        input: *capture,
                        output: aec.process(far, capture).unwrap(),
                    })
                })
                .unwrap();
            if measure {
                let at = (hop + 1) * HOP;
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
        let echo_loss = 10.0
            * (power(&capture[4 * RATE..6 * RATE]) / power(&output[4 * RATE..6 * RATE])).log10();
        let cleaned = &output[7 * RATE..10 * RATE];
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
            "NoiseTrim AEC: {echo_loss:.1} dB echo reduction, {voice_gain:+.2} dB speech gain, {treble_gain:+.2} dB at 10 kHz"
        );
        assert!(echo_loss > 8.0);
        assert!(metered_echo_reduction);
        assert!(voice_gain > -3.0);
        assert!(treble_gain.abs() < 0.1);
    }
}
