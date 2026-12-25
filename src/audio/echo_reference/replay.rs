//! Replay paired recordings through the same callback, clock, and processing
//! chain as a call, without opening a device or depending on wall-clock time.
use super::*;
use hound::{SampleFormat as WavFormat, WavReader, WavSpec, WavWriter};

struct Stages {
    mic: Vec<f32>,
    echo: Vec<f32>,
    output: Vec<f32>,
    spectra: Option<Vec<f32>>,
    timing: Vec<(usize, usize)>,
}

// Map each emitted block to the capture clock using only the actual delay
// reported at that instant. Keep the first presentation of repeated audio,
// and represent skipped samples by silence. Never fit a lag to clean speech.
fn append(dst: &mut Vec<f32>, block: Frame, offset: usize, delay: usize) {
    let start = offset.saturating_sub(delay);
    if start > dst.len() {
        dst.resize(start, 0.);
    }
    let skip = (dst.len() + delay).saturating_sub(offset);
    if skip < HOP {
        dst.extend_from_slice(&block[skip..]);
    }
}

// Both the benchmark and second training pass feed exactly these timestamped
// packets into the real callback. Nothing from a pending batch is visible.
fn loopback(
    render: &[f32],
    channels: usize,
    batch: usize,
) -> Result<(ReferenceStream, impl FnMut(usize) -> Instant + '_)> {
    ensure!((1..=6).contains(&batch), "Expected a 10 to 60 ms batch");
    let (writer, input) = RingBuffer::new(RATE / 4);
    let mut capture = reference_audio(writer, channels);
    let stream = ReferenceStream {
        input,
        errors: mpsc::channel().1,
        clock: ReferenceClock::new(RATE)?,
        primed: false,
    };
    let start = Instant::now();
    let mut packet = vec![0.; batch * HOP * channels];
    let deliver = move |offset: usize| {
        if (offset + HOP).is_multiple_of(batch * HOP) {
            let from = offset + HOP - batch * HOP;
            let source = render.get(from * channels..).unwrap_or_default();
            let count = source.len().min(packet.len());
            packet[..count].copy_from_slice(&source[..count]);
            packet[count..].fill(0.);
            capture(&packet, start + stamp::duration(from, RATE));
        }
        start + stamp::duration(offset, RATE)
    };
    Ok((stream, deliver))
}

type Scheduled = ([Frame; 2], usize, ReferenceChange);

pub(crate) fn scheduled_playback(
    render: &[f32],
    channels: usize,
    batch: usize,
) -> Result<Vec<Scheduled>> {
    ensure!(channels > 0 && render.len().is_multiple_of(HOP * channels));
    let (mut stream, mut deliver) = loopback(render, channels, batch)?;
    (0..render.len() / channels)
        .step_by(HOP)
        .map(|offset| {
            let frame = stream.read(deliver(offset))?;
            Ok(
                frame.map_or(([[0.; HOP]; 2], 0, ReferenceChange::Continuous), |r| {
                    ([r.samples, r.side], r.alignment, r.change)
                }),
            )
        })
        .collect()
}

fn replay(
    mic: &[f32],
    render: &[f32],
    channels: usize,
    batch: usize,
    checkpoint: Option<&[u8]>,
) -> Result<Stages> {
    ensure!(channels > 0 && render.len() == mic.len() * channels);
    let params = Params {
        echo_cancel: true,
        denoise: std::env::var_os("NOISETRIM_AEC_ONLY").is_none(),
        ..Params::default()
    };
    let mut pipeline = if params.denoise {
        Pipeline::new(params)?
    } else {
        ensure!(
            std::env::var_os("NOISETRIM_AEC_RECOVERY").is_none()
                && std::env::var_os("NOISETRIM_AEC_SPECTRA").is_none(),
            "Spectral traces and gain control require the denoiser"
        );
        Pipeline::with_denoiser(params, None)
    };
    if let Some(path) = std::env::var_os("NOISETRIM_AEC_RECOVERY") {
        pipeline.set_recovery_weights(&std::fs::read(path)?)?;
    }
    if std::env::var_os("NOISETRIM_AEC_SPECTRA").is_some() {
        *pipeline.spectrum_trace() = Some(Default::default());
    }
    let (stream, mut deliver) = loopback(render, channels, batch)?;
    let mut processor = ReferenceProcessor::new();
    processor.attach()?;
    if let Some(bytes) = checkpoint {
        processor.echo.as_mut().unwrap().set_test_weights(bytes)?;
    }
    let mut reference = EchoReference {
        enabled: true,
        current: Some(stream),
        processor: Some(processor),
        ..Default::default()
    };
    let mut stages = Stages {
        mic: Vec::new(),
        echo: Vec::new(),
        output: Vec::new(),
        spectra: None,
        timing: Vec::new(),
    };
    // Finish the final render batch and flush both delay lines.
    let end = mic.len() + MAX_ALIGNMENT + DELAY_SAMPLES + batch * HOP;
    for offset in (0..end).step_by(HOP) {
        let at = deliver(offset);
        let block = std::array::from_fn(|i| mic.get(offset + i).copied().unwrap_or_default());
        let mut held = 0;
        let (output, _) = pipeline.process_frame(&block, params, false, |filtered| {
            let frame = reference.process_at(filtered, at)?;
            held = frame.alignment;
            stages.mic.extend(filtered);
            append(&mut stages.echo, frame.output, offset, held);
            Some(frame)
        })?;
        let delay = if params.denoise {
            held + crate::dsp::denoiser_delay(held)
        } else {
            held
        };
        stages.timing.push((held, delay));
        append(&mut stages.output, output, offset, delay);
    }
    let processor = reference.processor.unwrap();
    ensure!(processor.echo.is_some(), "echo processor stopped");
    if params.denoise {
        stages.spectra = pipeline.spectrum_trace().take().map(|t| t.interleaved());
    }
    for samples in [&mut stages.mic, &mut stages.echo, &mut stages.output] {
        ensure!(samples.iter().all(|x| x.is_finite()));
        samples.truncate(mic.len());
        ensure!(samples.len() == mic.len());
    }
    Ok(stages)
}

fn read_wav(path: &str) -> Result<(Vec<f32>, usize)> {
    let reader = WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(spec.sample_rate == RATE as u32, "Expected 48 kHz: {path}");
    let samples = match (spec.sample_format, spec.bits_per_sample) {
        (WavFormat::Int, 16) => reader
            .into_samples::<i16>()
            .map(|s| s.map(|x| f32::from(x) / 32768.))
            .collect::<Result<Vec<_>, _>>()?,
        (WavFormat::Float, 32) => reader.into_samples::<f32>().collect::<Result<_, _>>()?,
        _ => anyhow::bail!("Expected PCM16 or float32: {path}"),
    };
    ensure!(!samples.is_empty() && samples.iter().all(|x| x.is_finite()));
    Ok((samples, usize::from(spec.channels)))
}

#[test]
#[ignore = "requires a NOISETRIM_AEC_MANIFEST of 48 kHz WAV pairs"]
fn replay_calls() -> Result<()> {
    let file = std::env::var("NOISETRIM_AEC_MANIFEST")?;
    let manifest = std::fs::read_to_string(file)?;
    ensure!(!manifest.trim().is_empty());
    let candidate = std::env::var_os("NOISETRIM_AEC_CHECKPOINT")
        .map(std::fs::read)
        .transpose()?;
    for line in manifest.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [mic, render, output, batch] = fields[..] else {
            anyhow::bail!("Expected mic, playback, output and batch in hops");
        };
        let (mic, channels) = read_wav(mic)?;
        ensure!(channels == 1, "Expected mono microphone");
        let (render, channels) = read_wav(render)?;
        // Some real capture files end a few packets after loopback.
        let len = mic.len().min(render.len() / channels);
        let stages = replay(
            &mic[..len],
            &render[..len * channels],
            channels,
            batch.parse()?,
            candidate.as_deref(),
        )?;
        if std::env::var_os("NOISETRIM_AEC_TIMING").is_some() {
            use std::io::{BufWriter, Write};
            let mut writer = BufWriter::new(std::fs::File::create(format!("{output}.timing"))?);
            for (aec, pipeline) in stages.timing.iter().take(len.div_ceil(HOP)) {
                writeln!(writer, "{aec},{pipeline}")?;
            }
            writer.flush()?;
        }
        if let Some(trace) = stages.spectra {
            use std::io::{BufWriter, Write};
            let mut writer = BufWriter::new(std::fs::File::create(format!("{output}.spectra"))?);
            for v in trace {
                writer.write_all(&v.to_le_bytes())?;
            }
            writer.flush()?;
        }
        let spec = WavSpec {
            channels: 3,
            sample_rate: RATE as u32,
            bits_per_sample: 32,
            sample_format: WavFormat::Float,
        };
        let mut writer = WavWriter::create(output, spec)?;
        for i in 0..len {
            writer.write_sample(stages.mic[i])?;
            writer.write_sample(stages.echo[i])?;
            writer.write_sample(stages.output[i])?;
        }
        writer.finalize()?;
    }
    Ok(())
}

// Packaged tests can run from a directory containing only the app and models.
fn clean_voice(name: &str) -> Result<Vec<f32>> {
    let path = format!(
        "{}/tests/fixtures/voicebank/clean/{name}.wav",
        env!("CARGO_MANIFEST_DIR")
    );
    let (samples, channels) = read_wav(&path)?;
    ensure!(channels == 1, "Expected mono fixture: {path}");
    Ok(samples)
}

#[test]
fn quiet_reply_during_loud_playback_survives_both_stages() -> Result<()> {
    for (batch, direct) in [(1, 48), (5, 841), (6, 48)] {
        preserve_reply(batch, direct)?;
    }
    Ok(())
}

fn preserve_reply(batch: usize, direct: usize) -> Result<()> {
    use crate::dsp::butterworth::HighPass;
    let remote = clean_voice("p226_004")?;
    let local = clean_voice("p257_017")?;
    let length = 8 * RATE;
    let level = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let far_gain = 0.085 / level(&remote);
    let voice_gain = 0.006 / level(&local);
    let far: Vec<_> = (0..length)
        .map(|i| (remote[i % remote.len()] * far_gain).clamp(-1., 1.))
        .collect();
    let mut near = vec![0.; length];
    // A brief interruption followed by a longer utterance. Keep the
    // loopback active through both, including the longest supported batches.
    let start = 3 * RATE;
    let reply = RATE * 3 / 5;
    for (i, sample) in near.iter_mut().enumerate() {
        let t = if (start..start + reply).contains(&i) {
            i - start + RATE * 3 / 5
        } else if i >= 4 * RATE {
            i - 4 * RATE
        } else {
            continue;
        };
        *sample = local[t % local.len()] * voice_gain;
    }
    let speaker = |i: usize, delay| i.checked_sub(delay).map_or(0., |j| (2. * far[j]).tanh());
    let mic: Vec<f32> = near
        .iter()
        .enumerate()
        .map(|(i, x)| {
            x + 0.17 * speaker(i, direct) - 0.06 * speaker(i, direct + 522)
                + 0.03 * speaker(i, direct + 1384)
        })
        .collect();
    let stereo: Vec<_> = far.iter().flat_map(|&x| [x, x]).collect();
    let stages = replay(&mic, &stereo, 2, batch, None)?;
    assert!(
        stages
            .timing
            .iter()
            .all(|&(_, delay)| delay == DELAY_SAMPLES)
    );
    let mut hp = HighPass::new(80.);
    for frame in near.as_chunks_mut::<HOP>().0 {
        hp.process(frame);
    }
    let power = |x: &[f32]| x.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
    for (label, samples) in [("AEC", stages.echo), ("Pipeline", stages.output)] {
        let far_only = RATE..start;
        let reduction =
            10. * (power(&stages.mic[far_only.clone()]) / power(&samples[far_only])).log10();
        let projection = |range: std::ops::Range<usize>| {
            let target = &near[range.clone()];
            let dot = target
                .iter()
                .zip(&samples[range])
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>();
            dot / power(target)
        };
        let short = projection(start..start + reply);
        let long = projection(4 * RATE..length);
        // Voice gain alone could reward leaving the entire mixture intact.
        let error = samples[start..start + reply]
            .iter()
            .zip(&near[start..start + reply])
            .map(|(&actual, &target)| f64::from(actual - target).powi(2))
            .sum::<f64>();
        let sdr = 10. * (power(&near[start..start + reply]) / error).log10();
        eprintln!(
            "Batch {batch}, {label} reduction {reduction:.2} dB, reply {short:.3}, speech {long:.3}, reply SDR {sdr:.2} dB"
        );
        assert!(reduction > 25.);
        assert!((0.70..1.20).contains(&short));
        assert!((0.70..1.20).contains(&long));
        assert!(sdr > 2.);
    }
    Ok(())
}

#[test]
fn independent_headphone_audio_does_not_change_the_denoised_voice() -> Result<()> {
    // Two different talkers. A valid loopback is not evidence that the
    // remote voice actually reached this microphone.
    let near = clean_voice("p232_014")?;
    let far = clean_voice("p236_040")?;
    let length = 4 * RATE;
    let mic: Vec<_> = near.into_iter().cycle().take(length).collect();
    let playback: Vec<_> = far.into_iter().cycle().take(length).collect();
    let silent = replay(&mic, &vec![0.; length], 1, 1, None)?;
    for batch in [1, 5] {
        let active = replay(&mic, &playback, 1, batch, None)?;
        assert!(active.echo == active.mic, "subtracted unrelated playback");
        assert!(
            active.output == silent.output,
            "unrelated playback changed DPDFNet output"
        );
        assert!(active.timing.iter().all(|&row| row == (0, DELAY_SAMPLES)));
    }
    Ok(())
}
#[test]
fn separated_and_phase_inverted_speakers_are_cancelled_without_added_delay() -> Result<()> {
    use crate::dsp::butterworth::HighPass;
    let length = 6 * RATE;
    let voice = |name, rms: f32| -> Result<Vec<f32>> {
        let samples = clean_voice(name)?;
        let power = samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32;
        let gain = rms / power.sqrt();
        Ok(samples
            .iter()
            .cycle()
            .take(length)
            .map(|x| (x * gain).clamp(-1., 1.))
            .collect())
    };
    let left = voice("p226_004", 0.06)?;
    let right = voice("p236_040", 0.06)?;
    let mut near = voice("p257_017", 0.012)?;
    let start = 3 * RATE;
    near[..start].fill(0.);
    let mut target = near.clone();
    let mut hp = HighPass::new(80.);
    for frame in target.as_chunks_mut::<HOP>().0 {
        hp.process(frame);
    }
    let power = |x: &[f32]| x.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
    for inverted in [false, true] {
        let stereo: Vec<_> = (0..length)
            .flat_map(|i| [left[i], if inverted { -left[i] } else { right[i] }])
            .collect();
        let mic: Vec<f32> = (0..length)
            .map(|i| {
                let at = |delay: usize, channel: usize| {
                    i.checked_sub(delay).map_or(0., |j| stereo[j * 2 + channel])
                };
                near[i] + 0.3 * at(381, 0) - 0.05 * at(953, 0)
                    + 0.18 * at(355, 1)
                    + 0.09 * at(664, 1)
            })
            .collect();
        let stages = replay(&mic, &stereo, 2, 1, None)?;
        assert!(
            stages
                .timing
                .iter()
                .all(|&(aec, total)| aec == 0 && total == DELAY_SAMPLES)
        );
        for (stage, x) in [("AEC", stages.echo), ("Pipeline", stages.output)] {
            let reduction =
                10. * (power(&stages.mic[RATE..start]) / power(&x[RATE..start])).log10();
            let dot = x[start..]
                .iter()
                .zip(&target[start..])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            let gain = dot / power(&target[start..]);
            let err = x[start..]
                .iter()
                .zip(&target[start..])
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>();
            let sdr = 10. * (power(&target[start..]) / err).log10();
            eprintln!(
                "Inverted {inverted}, {stage} reduction {reduction:.2} dB, gain {gain:.3}, SDR {sdr:.2} dB"
            );
            assert!(reduction > 15.);
            assert!((0.6..1.25).contains(&gain));
            assert!(sdr > 1.);
        }
    }
    Ok(())
}
