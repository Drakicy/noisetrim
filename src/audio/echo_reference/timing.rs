//! Sample-accurate delay checks and a device-free streaming profile.
use super::{tests::speech_fixture, *};

#[derive(Clone, Copy)]
enum Delivery {
    Batch(usize),
    Late(usize),
    // Native callback size and its delivery offset from the mic deadline.
    Packet(usize, usize, usize),
}

impl Delivery {
    fn frames(self) -> usize {
        match self {
            Self::Batch(n) => n * HOP,
            Self::Late(_) => HOP,
            Self::Packet(n, _, _) => n,
        }
    }

    fn available(self, due: usize) -> usize {
        match self {
            Self::Batch(_) => due / self.frames() * self.frames(),
            Self::Late(n) => due.saturating_sub(n),
            Self::Packet(n, phase, _) => due.saturating_sub(phase) / n * n,
        }
    }

    fn expected_age(self) -> usize {
        match self {
            Self::Batch(n) => (n - 1) * HOP,
            Self::Late(n) => n,
            Self::Packet(_, _, age) => age,
        }
    }
}

#[test]
fn measures_delay_with_timestamped_loopback_batches() -> Result<()> {
    for denoise in [false, true] {
        for batch in 1..=6 {
            // With a silent speaker there is no acoustic path.
            measure_latency(denoise, Delivery::Batch(batch), None, 70)?;
            // 1 ms of real acoustic delay, much shorter than a burst.
            measure_latency(denoise, Delivery::Batch(batch), Some(48), 70)?;
        }
        // The late monitor is still on time for a longer echo path.
        measure_latency(denoise, Delivery::Batch(5), Some(2_880), 70)?;
        // The last two deliveries exceed the denoiser's entire budget.
        // Include the first sample across this boundary and an uneven hop.
        for late in [177, 721, 1632, 2257, 2401, 2731] {
            measure_latency(denoise, Delivery::Late(late), Some(48), 70)?;
        }
        // 480 advances by 96 modulo 128. A complete queue read can
        // still miss the newest 32, 64 or 96 samples at the native tap.
        // A 60 ms callback arriving just after its deadline needs all
        // six hops, even though on-time delivery needs only five.
        for delivery in [
            Delivery::Packet(128, 0, 96),
            Delivery::Packet(2880, 23, 2880),
        ] {
            measure_latency(denoise, delivery, Some(48), 70)?;
            measure_latency(denoise, delivery, Some(4_800), 70)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "wall-clock profiling, run alone on an idle machine"]
fn profile_48khz_pipeline() -> Result<()> {
    for denoise in [false, true] {
        for batch in [1, 3, 5, 6] {
            measure_latency(denoise, Delivery::Batch(batch), Some(48), 1200)?;
        }
    }
    Ok(())
}

fn measure_latency(
    denoise: bool,
    delivery: Delivery,
    distance: Option<usize>,
    hops: usize,
) -> Result<()> {
    let profile = hops > 100;
    let params = Params {
        high_pass: false,
        denoise,
        echo_cancel: true,
        // A little dry signal keeps the impulse measurable.
        attenuation: 6,
        ..Params::default()
    };
    let mut pipeline = Pipeline::new(params)?;
    let mut processor = ReferenceProcessor::new();
    processor.attach()?;
    let mut clock = ReferenceClock::new(RATE)?;
    let origin = Instant::now();
    let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
    let mut output = Vec::with_capacity(HOP * hops);
    let mut runtime = Vec::with_capacity(hops);
    let mut seed = 0x7d13_af18_u32;
    let playback: Vec<_> = (0..hops * HOP)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if distance.is_some() {
                seed as i32 as f32 * 2.5e-11
            } else {
                0.
            }
        })
        .collect();
    let voice = speech_fixture()?;
    let pulse = 55 * HOP + 137;
    let mut sent = 0;
    for i in 0..hops {
        let end = delivery.available((i + 1) * HOP);
        if end > sent {
            tx.write_chunk_uninit(end - sent)?
                .fill_from_iter((sent..end).map(|j| stamp::Sample::new(playback[j], origin, j)));
            sent = end;
        }
        let raw = std::array::from_fn(|j| {
            let t = i * HOP + j;
            let remote = t
                .checked_sub(distance.unwrap_or(0))
                .map_or(0., |k| 0.3 * playback[k]);
            if t == pulse {
                0.7
            } else if profile && i > 100 {
                remote + 0.06 * voice[t % voice.len()]
            } else {
                remote
            }
        });
        let then = Instant::now();
        let mut r = [0.; HOP];
        let reset = clock.read(&mut rx, &mut r, origin + stamp::duration(i * HOP, RATE))?;
        if i >= 45 && matches!(delivery, Delivery::Packet(..)) {
            assert!(clock.running);
            let start = i * HOP - delivery.expected_age();
            let peak_error = r
                .iter()
                .zip(&playback[start..start + HOP])
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(
                peak_error < 0.0001,
                "frame {i} has a missing or misaligned playback sample ({peak_error})"
            );
        }
        let (frame, _) = pipeline.process_frame(&raw, params, true, |mic| {
            Some(processor.process(mic, clock.running.then(|| clock.block(r, reset))))
        })?;
        if i >= 100 {
            runtime.push(then.elapsed().as_secs_f64() * 1000.);
        }
        output.extend(frame);
    }
    let peak = output
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.abs().total_cmp(&y.abs()))
        .unwrap()
        .0;
    let held = if distance == Some(48) {
        delivery.expected_age()
    } else {
        0
    };
    assert_eq!(processor.alignment, held);
    let delay = peak as i64 - pulse as i64;
    eprintln!(
        "DPDFNet {denoise}, packets of {:.3} ms, path {distance:?}, AEC hold {held}, pipeline {delay} samples",
        delivery.frames() as f64 / 48.
    );
    let expected = if denoise {
        crate::dsp::DELAY_SAMPLES.max(held)
    } else {
        held
    };
    assert_eq!(delay, expected as i64);
    let normal = if denoise {
        crate::dsp::DELAY_SAMPLES
    } else {
        0
    };
    assert_eq!(pipeline.echo_delay_samples() + normal, peak - pulse);
    assert!(output[peak] > 0.03, "Impulse gain {}", output[peak] / 0.7);
    if profile {
        runtime.sort_by(f64::total_cmp);
        let n = runtime.len();
        let mean = runtime.iter().sum::<f64>() / n as f64;
        eprintln!(
            "Timing,denoise={denoise},packet_ms={},mean_ms={mean:.4},p50_ms={:.4},p95_ms={:.4},p99_ms={:.4},max_ms={:.4}",
            delivery.frames() as f64 / 48.,
            runtime[n / 2],
            runtime[95 * n / 100],
            runtime[99 * n / 100],
            runtime[n - 1]
        );
    }
    Ok(())
}

#[test]
fn short_echo_paths_preserve_local_speech_on_time_and_in_bursts() -> Result<()> {
    for (batch, distance) in [
        (1, 12),
        (1, 48),
        (5, 72),
        (6, 72),
        (5, 2880),
        (3, 2400),
        (5, 1440),
        (5, 1060),
        (6, 2592),
    ] {
        nearby_speaker(batch, distance)?;
    }
    Ok(())
}

fn nearby_speaker(batch: usize, distance: usize) -> Result<()> {
    let origin = Instant::now();
    let voice = speech_fixture()?;
    let mut seed = 0xb392_c507_u32;
    let speaker: Vec<_> = (0..4 * RATE)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i32 as f32 * 1.0e-10
        })
        .collect();
    let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
    let mut clock = ReferenceClock::new(RATE)?;
    let mut processor = ReferenceProcessor::new();
    processor.attach()?;
    let mut dry = Vec::new();
    let mut wet = Vec::new();
    for i in 0..400 {
        if (i + 1) % batch == 0 {
            let end = (i + 1) * HOP;
            let start = end - batch * HOP;
            tx.write_chunk_uninit(batch * HOP)?
                .fill_from_iter((start..end).map(|j| stamp::Sample::new(speaker[j], origin, j)));
        }
        let mic = std::array::from_fn(|j| {
            let t = i * HOP + j;
            let echo = t.checked_sub(distance).map_or(0., |k| 0.3 * speaker[k]);
            let local = t.checked_sub(2 * RATE).and_then(|k| voice.get(k));
            echo + local.copied().unwrap_or_default()
        });
        let mut r = [0.; HOP];
        let reset = clock.read(&mut rx, &mut r, origin + stamp::duration(i * HOP, RATE))?;
        let frame = processor.process(&mic, clock.running.then(|| clock.block(r, reset)));
        dry.extend(frame.input);
        wet.extend(frame.output);
    }
    let power = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
    assert!(power(&wet[RATE..2 * RATE]) < 0.01 * power(&dry[RATE..2 * RATE]));
    eprintln!(
        "Speaker distance {distance}, packet {batch}, microphone hold {}",
        processor.alignment
    );
    let late = (batch - 1) * HOP;
    if distance >= late + 384 {
        assert_eq!(processor.alignment, 0);
    }
    // Require a true fractional-hop hold, within 1 ms of the
    // calculated budget including the 5 ms direct-path margin.
    let budget = late.saturating_sub(distance.saturating_sub(HOP / 2));
    assert!(processor.alignment.abs_diff(budget) <= HOP / 10);
    let start = 2 * RATE + processor.alignment;
    let projection = voice
        .iter()
        .zip(&wet[start..])
        .map(|(x, y)| x * y)
        .sum::<f32>();
    let gain = projection / power(&voice);
    assert!((0.7..1.1).contains(&gain), "local speech gain {gain}");
    Ok(())
}

#[test]
fn speech_with_independent_rates_and_uneven_delivery() -> Result<()> {
    for (packet, ppm, distance) in [
        (128, 180., 72),
        (256, -180., 72),
        (480, 180., 72),
        (960, -180., 2400),
        (1920, 180., 72),
        (1920, 160., 1060),
        (1920, -160., 1060),
        (2880, -160., 1060),
    ] {
        drifting_pair(packet, ppm, distance)?;
    }
    Ok(())
}

fn drifting_pair(packet: usize, ppm: f64, distance: usize) -> Result<()> {
    let voice = speech_fixture()?;
    let actual = RATE as f64 * (1. + ppm * 1e-6);
    let mut random = 0x9fad_a638u32;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    // A band-limited probe, with a different near speaker half way through.
    let mut level = 0.;
    let playback: Vec<_> = (0..7 * RATE)
        .map(|_| {
            level = 0.76 * level + 0.24 * (next() as i32 as f32 * 1.0e-10);
            level
        })
        .collect();
    let mut clock = ReferenceClock::new(RATE)?;
    let mut processor = ReferenceProcessor::new();
    processor.attach()?;
    let mut sent = 0;
    let origin = Instant::now();
    let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
    let mut resets = 0;
    let mut dry = 0.;
    let mut wet = 0.;
    let mut dot = 0.;
    let mut target = 0.;
    let mut shifts = 0;
    for block in 0..600 {
        let start = block * HOP;
        let mic_at = origin + stamp::duration(start, RATE);
        // Packet arrival varies by up to 1.5 ms. Timestamps preserve the
        // samples' physical positions even on a bursty callback thread.
        let end = (((block + 1) as f64 * 0.01) * actual) as usize;
        let ready = end.saturating_sub(next() as usize % 73);
        while ready >= sent + packet {
            let at = origin + Duration::from_secs_f64(sent as f64 / actual);
            tx.write_chunk_uninit(packet)?
                .fill_from_iter((0..packet).map(|i| stamp::Sample::new(playback[sent + i], at, i)));
            sent += packet;
        }
        let mut r = [0.; HOP];
        let reset = clock.read(&mut rx, &mut r, mic_at)?;
        resets += usize::from(reset);
        let local = |n: usize| {
            n.checked_sub(3 * RATE)
                .and_then(|i| voice.get(i))
                .copied()
                .unwrap_or_default()
        };
        let mic = std::array::from_fn(|i| {
            let t = start + i;
            let source = (t.saturating_sub(distance) as f64 / RATE as f64) * actual;
            let k = source as usize;
            let v = playback[k] + source.fract() as f32 * (playback[k + 1] - playback[k]);
            local(t) + if t >= distance { 0.25 * v } else { 0. }
        });
        let previous = processor.alignment;
        let f = processor.process(&mic, clock.running.then(|| clock.block(r, reset)));
        if block > 100 && previous != f.alignment {
            shifts += 1;
        }
        if (200..300).contains(&block) || (450..580).contains(&block) {
            for (&x, &y) in f.input.iter().zip(&f.output) {
                dry += x * x;
                wet += y * y;
            }
        }
        if (300..410).contains(&block) {
            for (i, &x) in f.output.iter().enumerate() {
                let y = local(start + i - f.alignment);
                dot += x * y;
                target += y * y;
            }
        }
    }
    let gain = dot / target;
    let cut = 10. * (dry / wet).log10();
    eprintln!(
        "packet {packet}, {ppm} ppm, resets {resets}, shifts {shifts}, hold {}, cut {cut:.2}, voice {gain:.3}",
        processor.alignment
    );
    assert!((0.7..1.15).contains(&gain), "voice gain {gain}");
    assert!(cut > 12., "speaker reduction {cut}");
    Ok(())
}

#[test]
fn changing_playback_timing_does_not_skip_or_duplicate_local_speech() -> Result<()> {
    // All speaker correction is bypassed. The existing denoiser should
    // receive exactly the same speech in order, even while the clock moves.
    let voice = speech_fixture()?;
    for attenuation in [6, 100] {
        let params = Params {
            echo_cancel: true,
            high_pass: false,
            attenuation,
            ..Params::default()
        };
        let mut path = Pipeline::new(params)?;
        let mut dry = path.clone();
        let mut mic = Delay::new(MAX_ALIGNMENT);
        let mut worst = 0f32;
        let mut count = 0;
        for i in 0..165 {
            let frame = std::array::from_fn(|j| voice[(i * HOP + j) % voice.len()]);
            let hold = match i {
                30..=48 => 4 * HOP,
                49..=61 => 5 * HOP,
                62..=78 => HOP,
                91..=106 => 813,
                107..=131 => 177,
                132..=148 => 2257,
                _ => 0,
            };
            let delayed = mic.tap(hold, &frame);
            mic.push(frame);
            let (y, _) = path.process_frame(&frame, params, false, |_| {
                Some(EchoFrame {
                    input: delayed,
                    output: delayed,
                    pending: hold,
                    alignment: hold,
                    hint: None,
                })
            })?;
            let (x, _) = dry.process(&frame, params)?;
            let peak = x
                .iter()
                .zip(y)
                .map(|(&a, b)| (a - b).abs())
                .fold(0., f32::max);
            if peak > 1e-5 {
                count += 1;
            }
            worst = worst.max(peak);
        }
        eprintln!("Attenuation {attenuation}, identity-path error {worst}, affected {count} hops");
        assert!(worst < 1e-5);
    }
    Ok(())
}

#[test]
fn returning_to_on_time_packets_releases_the_microphone_hold() -> Result<()> {
    let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
    let mut clock = ReferenceClock::new(RATE)?;
    let mut processor = ReferenceProcessor::new();
    processor.attach()?;
    let origin = Instant::now();
    let mut sent = 0;
    let mut restored = 0;
    let voice = speech_fixture()?;
    let source = |i: usize| voice[i % voice.len()];
    let mut transitions = 0;
    let mut before = 0;
    for i in 0..510 {
        let batch = if i < 180 { 6 } else { 1 };
        let end = (i + 1) / batch * batch * HOP;
        if end > sent {
            tx.write_chunk_uninit(end - sent)?
                .fill_from_iter((sent..end).map(|j| stamp::Sample::new(source(j), origin, j)));
            sent = end;
        }
        let raw = std::array::from_fn(|j| {
            (i * HOP + j)
                .checked_sub(48)
                .map_or(0., |k| 0.6 * source(k))
        });
        let mut r = [0.; HOP];
        let reset = clock.read(&mut rx, &mut r, origin + stamp::duration(i * HOP, RATE))?;
        let f = processor.process(&raw, clock.running.then(|| clock.block(r, reset)));
        if (140..300).contains(&i) {
            assert_eq!(f.alignment, 5 * HOP);
        }
        if i >= 140 && before != f.alignment {
            transitions += 1;
        }
        if i >= 395 {
            assert_eq!(f.alignment, 0);
            assert_eq!(f.input, raw);
            if f.output.iter().zip(raw).any(|(x, y)| *x != y) {
                restored += 1;
            }
        }
        before = f.alignment;
    }
    assert_eq!(transitions, 1);
    assert!(restored > 50);
    Ok(())
}

#[test]
fn muted_speakers_release_late_audio_and_resume_cancellation() -> Result<()> {
    // The volume control can be in software (loopback also goes silent)
    // or on the external amplifier (packets keep arriving at full level).
    let voice = speech_fixture()?;
    let mut seed = 0x7d24_00e2_u32;
    let playback: Vec<_> = (0..7 * RATE)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i32 as f32 * 1.0e-10
        })
        .collect();
    const AGE: usize = 3 * HOP;
    for hardware in [false, true] {
        let mut processor = ReferenceProcessor::new();
        processor.attach()?;
        let source = |i: usize, delay: usize, audible: bool| {
            let Some(j) = i.checked_sub(delay) else {
                return 0.;
            };
            if (2 * RATE..5 * RATE).contains(&j) && (audible || !hardware) {
                0.
            } else {
                playback[j]
            }
        };
        let mut dry = [0.; 2];
        let mut wet = [0.; 2];
        for i in 0..700 {
            let mic = std::array::from_fn(|k| {
                let j = i * HOP + k;
                let local = if (225..480).contains(&i) {
                    voice[j % voice.len()]
                } else {
                    0.
                };
                0.35 * source(j, 48, true) + local
            });
            let packet = Render {
                samples: std::array::from_fn(|k| source(i * HOP + k, AGE, false)),
                side: [0.; HOP],
                change: ReferenceChange::Continuous,
                alignment: AGE,
            };
            let f = processor.process(&mic, Some(packet));
            if (360..490).contains(&i) {
                assert_eq!(
                    f.alignment, 0,
                    "delayed while muted at {i}, hardware={hardware}"
                );
                assert!(
                    f.input == mic && f.output == mic,
                    "dry audio changed at {i}, hardware={hardware}"
                );
                assert!(f.hint.is_none());
            }
            if (100..200).contains(&i) || (600..700).contains(&i) {
                assert_eq!(
                    f.alignment, AGE,
                    "missing reference at {i}, hardware={hardware}"
                );
                let after = usize::from(i >= 600);
                dry[after] += f.input.iter().map(|x| x * x).sum::<f32>();
                wet[after] += f.output.iter().map(|x| x * x).sum::<f32>();
            }
        }
        for i in 0..2 {
            assert!(wet[i] < 0.01 * dry[i], "period {i} did not reach 20 dB");
        }
    }
    Ok(())
}

// The impulse test deliberately retains some dry input so the denoiser
// cannot remove its marker. Recheck with ordinary speech at full strength
// while two independent playback channels are acoustically active.
#[test]
fn full_strength_overlap_keeps_the_original_voice_timeline() -> Result<()> {
    for batch in [1, 5, 6] {
        measure_overlap(Some(batch), 340, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "wall-clock profiling, run alone on an idle machine"]
fn profile_stereo_and_denoiser_alone() -> Result<()> {
    for denoise_only in [true, false] {
        for batch in [1, 3, 5, 6] {
            if denoise_only && batch != 1 {
                continue;
            }
            measure_overlap((!denoise_only).then_some(batch), 1200, true)?;
        }
    }
    Ok(())
}

fn measure_overlap(batch: Option<usize>, hops: usize, profile: bool) -> Result<()> {
    let params = Params {
        echo_cancel: batch.is_some(),
        high_pass: false,
        ..Params::default()
    };
    let mut pipeline = Pipeline::new(params)?;
    let mut processor = ReferenceProcessor::new();
    if batch.is_some() {
        processor.attach()?;
    }
    let voice = speech_fixture()?;
    let onset = 2 * RATE + 137;
    let mut seed = 0x9656_9d2b_u32;
    let speaker: Vec<f32> = (0..2 * hops * HOP)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as i32 as f32 * 3.0e-11
        })
        .collect();
    let packets = super::replay::scheduled_playback(&speaker, 2, batch.unwrap_or(1))?;
    let mut output = Vec::with_capacity(hops * HOP);
    let mut time = Vec::with_capacity(hops);
    let mut processed = 0;
    for (i, ([samples, side], alignment, change)) in packets.into_iter().enumerate() {
        let mic = std::array::from_fn(|j| {
            let at = i * HOP + j;
            let left = at.checked_sub(48).map_or(0., |k| speaker[2 * k]);
            let right = at.checked_sub(103).map_or(0., |k| speaker[2 * k + 1]);
            let near = at.checked_sub(onset).map_or(0., |k| voice[k % voice.len()]);
            0.37 * left + 0.15 * right + near
        });
        let start = Instant::now();
        let (y, _) = pipeline.process_frame(&mic, params, false, |input| {
            batch.map(|_| {
                let frame = processor.process(
                    input,
                    Some(Render {
                        samples,
                        side,
                        change,
                        alignment,
                    }),
                );
                processed += usize::from(frame.hint.is_some());
                frame
            })
        })?;
        if i >= 210 && profile {
            time.push(start.elapsed().as_secs_f64() * 1_000.);
        }
        output.extend(y);
    }
    if batch.is_some() {
        assert!(
            processed > hops / 2,
            "Active hints on only {processed} of {hops} hops"
        );
    }
    let dot = |lag| {
        voice
            .iter()
            .zip(&output[onset + lag..])
            .step_by(4)
            .map(|(x, y)| x * y)
            .sum::<f32>()
    };
    let (lag, peak) = (0..=4_000usize)
        .map(|k| (k, dot(k)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let gain = peak / voice.iter().step_by(4).map(|x| x * x).sum::<f32>();
    eprintln!(
        "Stereo packet {batch:?}, speech delay {lag} samples, gain {gain}, {processed} hints"
    );
    assert!(lag.abs_diff(crate::dsp::DELAY_SAMPLES) <= 3);
    assert!(gain > 0.35);
    if profile {
        time.sort_by(f64::total_cmp);
        let n = time.len();
        let mean = time.iter().sum::<f64>() / n as f64;
        eprintln!(
            "Stereo,packet_ms={},mean_ms={mean:.4},p50_ms={:.4},p95_ms={:.4},p99_ms={:.4},max_ms={:.4}",
            batch.unwrap_or(0) * 10,
            time[n / 2],
            time[95 * n / 100],
            time[99 * n / 100],
            time[n - 1]
        );
    }
    Ok(())
}

#[test]
fn native_tap_keeps_the_stereo_prefix_only_across_contiguous_reads() -> Result<()> {
    let origin = Instant::now();
    for skip in [0, HOP] {
        let (mut tx, mut rx) = RingBuffer::new(HOP * 3);
        let mut clock = ReferenceClock::new(RATE)?;
        let mut frame = [0.; HOP];
        for base in [0, HOP + skip] {
            tx.write_chunk_uninit(HOP)?
                .fill_from_iter((base..base + HOP).map(|t| {
                    let mut sample = stamp::Sample::new((t + 1) as f32, origin, t);
                    sample.side = -sample.value;
                    sample
                }));
        }
        clock.native(&mut rx, &mut frame, 0., HOP)?;
        rx.read_chunk(HOP)?.commit_all();
        clock.running = true;
        clock.lag = 0.01;
        clock.next_input = Some(origin + stamp::duration(HOP, RATE));
        frame.fill(0.);
        clock.side.fill(0.);
        let at = clock.lag - 9.25 / RATE as f64;
        clock.native(&mut rx, &mut frame, at, HOP)?;
        for (j, &sample) in frame[..9].iter().enumerate() {
            let expected = if skip == 0 {
                (HOP + j + 1) as f32 - 9.25
            } else {
                0.
            };
            assert_eq!(sample, expected);
            assert_eq!(clock.side[j], -expected);
        }
    }
    Ok(())
}

#[test]
fn short_render_tails_require_repetition_and_respect_the_existing_reserve() {
    let mut late = Shortfall::default();
    for _ in 0..5 {
        // A single missed deadline followed by 200 ms of timely
        // delivery cannot reset a converged room filter.
        assert_eq!(late.observe(96, 0), None);
        for _ in 0..20 {
            assert_eq!(late.observe(0, 0), None);
        }
    }
    for _ in 0..12 {
        assert_eq!(late.observe(5, 0), None);
        assert_eq!(late.observe(122, 0), None);
        assert_eq!(late.observe(HOP + 71, HOP), None);
        let budget = crate::dsp::DELAY_SAMPLES;
        assert_eq!(late.observe(budget + 96, budget), None);
    }
    // A repeating 128-frame cycle has 96, 64, 32, 0 samples late.
    for missing in [96, 64, 32, 0, 96] {
        assert_eq!(late.observe(missing, 0), None);
    }
    assert_eq!(late.observe(64, 0), Some(96));
    let mut late = Shortfall::default();
    for _ in 0..4 {
        assert_eq!(late.observe(HOP + 72, HOP), None);
    }
    assert_eq!(late.observe(HOP + 72, HOP), Some(HOP + 96));
}

#[test]
fn short_render_tail_reuses_the_room_only_on_the_same_clock() -> Result<()> {
    let origin = Instant::now();
    for skip in [0, 5] {
        let mut clock = ReferenceClock::new(RATE)?;
        let (mut tx, mut rx) = RingBuffer::new(RATE / 4);
        let mut sent = 0;
        let mut changes = Vec::new();
        // Queue 128-sample callbacks. A 480-sample microphone block
        // does not always have its last 32, 64 or 96 samples available.
        let mut interrupted = false;
        for i in 0..100 {
            if skip > 0 && !interrupted && clock.shortfall.count >= 4 {
                interrupted = true;
                clock.pause()?;
                for gap in i..i + skip {
                    let mut r = [0.; HOP];
                    let reset =
                        clock.read(&mut rx, &mut r, origin + stamp::duration(gap * HOP, RATE))?;
                    assert!(!reset);
                    assert_eq!(clock.block(r, reset).change, ReferenceChange::Continuous);
                }
                clock.target_lag = ReferenceClock::LAG + 96. / RATE as f64;
            }
            let at = i + if interrupted { skip } else { 0 };
            let end = (at + 1) * HOP / 128 * 128;
            tests::fill_input(&mut tx, origin, sent, end, RATE)?;
            sent = end;
            let mut r = [0.; HOP];
            let reset = clock.read(&mut rx, &mut r, origin + stamp::duration(at * HOP, RATE))?;
            if reset {
                changes.push(clock.block(r, reset).change);
            }
        }
        assert_eq!(
            changes,
            vec![
                ReferenceChange::Restart,
                if interrupted {
                    ReferenceChange::Restart
                } else {
                    ReferenceChange::Recheck
                }
            ]
        );
        assert_eq!(interrupted, skip > 0);
        assert_eq!(clock.alignment(), 96);
    }
    Ok(())
}
