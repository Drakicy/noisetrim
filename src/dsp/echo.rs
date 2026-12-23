//! Full-band, streaming echo control. After the packet clock has aligned the
//! two streams, find the acoustic delay, subtract the linear echo, then
//! suppress the residual. DPDFNet stays downstream of this entire stage.
mod align;
mod fft;
mod filter;
mod mask;
use super::{Delay, Frame, HOP};
use align::Aligner;
use anyhow::Result;
use fft::Fft;
use filter::Filter;
use mask::{CENTER, Mask};
use realfft::num_complex::Complex32;

const BINS: usize = HOP + 1;
type Spectrum = [Complex32; BINS];
pub(crate) const AEC_DELAY: usize = 96;
const LEFT: usize = HOP - AEC_DELAY;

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

pub(crate) struct EchoCancellation {
    align: Aligner,
    filter: Filter,
    fft: Fft,
    mask: Mask,
    previous: [Frame; 3],
    window: [f32; HOP * 2],
    delay: Delay,
    direct: Delay,
    tail: [f32; AEC_DELAY],
    applying_mask: bool,
}
impl EchoCancellation {
    pub(crate) fn new() -> Result<Self> {
        // Use the entire preceding hop for analysis but only overlap the last
        // 2 ms for synthesis. The short right edge keeps the existing latency.
        use std::f32::consts::FRAC_PI_2;
        let window = std::array::from_fn(|i| {
            if i < LEFT {
                (FRAC_PI_2 * (i as f32 + 0.5) / LEFT as f32).sin()
            } else if i < HOP + LEFT {
                1.
            } else {
                (FRAC_PI_2 * ((i - HOP - LEFT) as f32 + 0.5) / AEC_DELAY as f32).cos()
            }
        });
        Ok(Self {
            align: Aligner::new(),
            filter: Filter::new(),
            fft: Fft::new(2 * HOP),
            mask: Mask::new()?,
            previous: [[0.; HOP]; 3],
            window,
            delay: Delay::new(AEC_DELAY),
            direct: Delay::new(HOP / 2),
            tail: [0.; AEC_DELAY],
            applying_mask: false,
        })
    }

    fn reset_filter(&mut self) {
        self.filter.clear();
        self.mask.reset();
        self.direct.clear();
        self.previous.fill([0.; HOP]);
        self.tail.fill(0.);
        self.applying_mask = false;
    }

    // Only the previous correction belongs to these samples. While
    // bypassed, preserve the dry tail through the first active block.
    fn release(&mut self, mut output: Frame) -> Frame {
        if self.applying_mask {
            for (v, tail) in output.iter_mut().zip(self.tail) {
                *v += tail;
            }
            self.tail.fill(0.);
            self.applying_mask = false;
        }
        output
    }

    pub(crate) fn reset_reference(&mut self) {
        self.align.clear();
        self.reset_filter();
    }

    fn analyse(&mut self, channel: usize, current: &Frame) -> Result<Spectrum> {
        let prev = &mut self.previous[channel];
        for ((a, &x), &w) in self
            .fft
            .time
            .iter_mut()
            .zip(prev.iter().chain(current))
            .zip(&self.window)
        {
            *a = x * w;
        }
        *prev = *current;
        self.fft.forward()?;
        Ok(self.fft.bins.as_ref().try_into().unwrap())
    }

    pub(crate) fn process(&mut self, reference: &Frame, mic: &Frame) -> Result<Frame> {
        let (render, jumped) = self.align.push(mic, reference)?;
        if jumped {
            self.reset_filter();
        }
        let estimate = self.filter.run(&mut self.fft, &render, mic, &self.align)?;
        let error = std::array::from_fn(|i| mic[i] - estimate[i]);
        let mut output = self.delay.push(error);
        let direct = self.direct.push(render);
        if self.filter.render_age > filter::PARTS {
            self.previous = [direct, estimate, error];
            self.mask.reset();
            return Ok(self.release(output));
        }
        let x = self.analyse(0, &direct)?;
        let y = self.analyse(1, &estimate)?;
        let e = self.analyse(2, &error)?;
        let gains = self.mask.predict(&x, &y, &e);
        if self.filter.suspended || (!self.filter.trusted && !self.align.recent()) {
            return Ok(self.release(output));
        }
        // A weak linear prediction at high frequencies can make residual
        // playback look like a local consonant. Ease the mask and restore
        // full treble protection as soon as the speech head detects speech.
        let activity = self.mask.activity;
        let attenuation = 1. - 0.68 * (1. - activity / 0.12).max(0.).powi(2);
        let treble_protection = 1. - 0.85 * (1. - 5. * activity).max(0.);
        let mut j = 0;
        for (k, v) in self.fft.bins.iter_mut().enumerate() {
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
            gain /= 1. - 0.65 * activity * (1. - gain);
            gain *= attenuation;
            // Preserve narrow near-end components that dominate their bins.
            let echo = y[k].norm_sqr();
            let residual = e[k].norm_sqr();
            let protect = if k >= 160 {
                treble_protection * (0.1 * residual / (echo + 1e-8)).min(1.)
            } else {
                0.
            };
            *v = e[k] * ((gain - 1.) * (1. - protect));
        }
        // Transform only the correction. A unity mask leaves the linear
        // residual bit-exact and never routes the dry signal through an FFT.
        self.fft.inverse()?;
        for (i, sample) in output.iter_mut().enumerate() {
            let change = self.fft.time[LEFT + i];
            if i < AEC_DELAY {
                let c = self.window[HOP + LEFT + i];
                if self.applying_mask {
                    *sample += self.tail[i] + change * (1. - c * c);
                }
                self.tail[i] = self.fft.time[HOP + LEFT + i] * c;
            } else if !self.applying_mask && i < 2 * AEC_DELAY {
                *sample += change * ((i - AEC_DELAY + 1) as f32 / AEC_DELAY as f32);
            } else {
                *sample += change;
            }
        }
        self.applying_mask = true;
        Ok(output)
    }
}
#[cfg(test)]
mod tests {
    use std::{f64::consts::TAU, io::Cursor};

    use super::*;
    use crate::dsp::{Delay, EchoFrame, Params, Pipeline, RATE, rms};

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
        let energy = |start, stop| {
            power(&cleaned[start + AEC_DELAY..stop + AEC_DELAY]) / power(&capture[start..stop])
        };
        assert!(energy(RATE, 2 * RATE) < 0.1);
        assert_eq!(
            &cleaned[3 * RATE + AEC_DELAY..4 * RATE + AEC_DELAY],
            &capture[3 * RATE..4 * RATE]
        );
        assert!(energy(9 * RATE / 2, 5 * RATE - AEC_DELAY) < 0.1);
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
            "NoiseTrim AEC: {echo_loss:.1} dB echo reduction, {voice_gain:+.2} dB speech gain, {treble_gain:+.2} dB at 10 kHz"
        );
        assert!(echo_loss > 8.0);
        assert!(metered_echo_reduction);
        assert!(voice_gain > -3.0);
        assert!(treble_gain.abs() < 0.1);
    }
}
