//! Export features from the streaming code. The clean microphone target
//! enters only the label computation, never the adaptive filter.
use super::*;
use crate::{
    audio::scheduled_playback,
    dsp::{MAX_ECHO_HOLD, RATE, butterworth::HighPass},
};
use anyhow::{Context, ensure};
use std::io::{BufWriter, Write};

impl EchoCancellation {
    // Candidate loading is available only to the offline replay test. The app
    // always uses its embedded or digest-checked portable weights.
    pub(crate) fn set_test_weights(&mut self, bytes: &[u8]) -> Result<()> {
        self.mask.set_test_weights(bytes)
    }
}

#[test]
fn rejects_malformed_candidates() -> Result<()> {
    let mut aec = EchoCancellation::new()?;
    let mut weights = include_bytes!("weights.f32").to_vec();
    aec.set_test_weights(&weights)?;
    assert!(aec.set_test_weights(&weights[1..]).is_err());
    weights[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(aec.set_test_weights(&weights).is_err());
    Ok(())
}

#[test]
#[ignore = "requires NOISETRIM_AEC_TRAIN with 48 kHz training triples"]
fn extract_features() -> Result<()> {
    let path = std::env::var("NOISETRIM_AEC_TRAIN")?;
    let manifest = std::fs::read_to_string(path)?;
    let teacher = std::env::var_os("NOISETRIM_AEC_TEACHER")
        .map(std::fs::read)
        .transpose()?;
    ensure!(!manifest.trim().is_empty());
    for line in manifest.lines() {
        let mut fields = line.split('\t');
        let input = fields.next().context("Expected input WAV")?;
        let output = fields.next().context("Expected output file")?;
        let batch = fields.next().map(str::parse::<usize>).transpose()?;
        ensure!(fields.next().is_none());
        let reader = hound::WavReader::open(input)?;
        let spec = reader.spec();
        ensure!(spec.sample_rate == RATE as u32 && matches!(spec.channels, 3 | 4));
        let channels = usize::from(spec.channels);
        let samples = reader
            .into_samples::<f32>()
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(!samples.is_empty() && samples.len().is_multiple_of(HOP * channels));
        let schedule = if let Some(batch) = batch {
            let render: Vec<_> = samples
                .chunks_exact(channels)
                .flat_map(|frame| frame[..channels - 2].iter().copied())
                .collect();
            Some(scheduled_playback(&render, channels - 2, batch)?)
        } else {
            None
        };
        let mut writer = BufWriter::new(std::fs::File::create(output)?);
        let mut aec = EchoCancellation::new()?;
        if let Some(weights) = &teacher {
            aec.set_test_weights(weights)?;
        }
        let mut hp = HighPass::new(80.);
        let mut clean_hp = hp.clone();
        let mut previous = [0.; HOP];
        let mut mic_delay = Delay::new(MAX_ECHO_HOLD);
        let mut target_delay = Delay::new(MAX_ECHO_HOLD);
        let mut held = 0;
        for (frame, block) in samples.chunks_exact(HOP * channels).enumerate() {
            let mut mic = [0.; HOP];
            let mut clean = [0.; HOP];
            let ([mut reference, mut side], age, change) = schedule.as_ref().map_or(
                ([[0.; HOP]; 2], 0, ReferenceChange::Continuous),
                |schedule| schedule[frame],
            );
            for (i, sample) in block.chunks_exact(channels).enumerate() {
                if schedule.is_none() {
                    let left = sample[0].clamp(-1., 1.);
                    let right = if channels == 4 {
                        sample[1].clamp(-1., 1.)
                    } else {
                        left
                    };
                    reference[i] = 0.5 * (left + right);
                    side[i] = 0.5 * (left - right);
                }
                mic[i] = sample[channels - 2];
                clean[i] = sample[channels - 1];
            }
            hp.process(&mut mic);
            clean_hp.process(&mut clean);
            let previous_hold = aec.reanchor(change, age, held, false);
            let synced = mic_delay.tap(age, &mic);
            let (aligned, hold, jumped) =
                aec.track(&reference, &side, &synced, age, previous_hold)?;
            // The tap and any crossfade are decided solely by the live inputs.
            let mic = mic_delay.advance(&mic, held, hold);
            let clean = target_delay.advance(&clean, held, hold);
            held = hold;
            let reset = change != ReferenceChange::Continuous || jumped;
            if reset {
                previous.fill(0.);
            }
            let (_, analysis) = aec.analyze_frame(&aligned, &mic)?;
            // The previous block's speech decision controls the filter's
            // learning rate. A frozen first pass can provide this feedback
            // without exposing any clean labels to the processing path.
            if teacher.is_some() {
                aec.applying_mask = analysis.as_ref().is_some_and(|frame| {
                    aec.gains = aec.mask.predict(&frame.features);
                    aec.should_apply_mask()
                });
            }
            // A delay jump resets the mask even in continuous playback.
            // Export it separately so training can restart the recurrence
            // on this frame without hiding an active first syllable.
            let apply = analysis.is_some() && aec.should_apply_mask();
            for flag in [reset, apply] {
                writer.write_all(&f32::from(flag).to_le_bytes())?;
            }
            let label = aec.spectrum(&previous, &clean)?;
            previous = clean;
            // The final three values describe the clean and interference
            // powers and their normalized real cross term. Zero features
            // mark inactive playback (GRU reset).
            let mut k = 0;
            for (j, width) in mask::WIDTH.into_iter().enumerate() {
                let mut row = [0f32; 27];
                if let Some(frame) = &analysis {
                    row[..24].copy_from_slice(&frame.features[j]);
                    for (&target, &observed) in label[k..k + width]
                        .iter()
                        .zip(&frame.residual[k..k + width])
                    {
                        let noise = observed - target;
                        row[24] += target.norm_sqr();
                        row[25] += noise.norm_sqr();
                        row[26] += target.re * noise.re + target.im * noise.im;
                    }
                    row[26] /= (row[24] * row[25] + 1e-28).sqrt();
                }
                for v in row {
                    writer.write_all(&v.to_le_bytes())?;
                }
                k += width;
            }
        }
        writer.flush()?;
    }
    Ok(())
}
