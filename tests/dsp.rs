use std::{f32::consts::TAU, io::Cursor, time::Instant};

use noisetrim::dsp::{
    DELAY_SAMPLES, Frame, HOP, Params, Pipeline, RATE, butterworth::HighPass, rms,
};

fn tone(hop: usize, hz: f32, amplitude: f32) -> Frame {
    std::array::from_fn(|i| amplitude * (TAU * hz * (hop * HOP + i) as f32 / RATE as f32).sin())
}

fn speech() -> Vec<f32> {
    hound::WavReader::new(Cursor::new(include_bytes!("fixtures/speech.wav")))
        .unwrap()
        .into_samples::<i16>()
        .map(|sample| f32::from(sample.unwrap()) / 32768.0)
        .collect()
}

fn noise(seed: &mut u32) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    (*seed as f64 / u32::MAX as f64 * 2.0 - 1.0) as f32
}

fn powers(input: &[f32]) -> f64 {
    input.iter().map(|&x| f64::from(x).powi(2)).sum()
}

#[test]
fn butterworth_response() {
    for (hz, expected, tolerance) in [(20.0, -24.1, 0.6), (80.0, -3.0, 0.3), (1_000.0, 0.0, 0.08)] {
        let mut filter = HighPass::new(80.0);
        let mut source = Vec::new();
        let mut output = Vec::new();
        for hop in 0..100 {
            let frame = tone(hop, hz, 0.25);
            let mut wet = frame;
            filter.process(&mut wet);
            if hop >= 50 {
                source.extend(frame);
                output.extend(wet);
            }
        }
        let attenuation = 10.0 * (powers(&output) / powers(&source)).log10();
        eprintln!("Butterworth {hz} Hz: {attenuation:.2} dB");
        assert!(
            (attenuation - expected).abs() <= tolerance,
            "{hz}: {attenuation}"
        );
    }
}

#[test]
fn dpdfnet_reduces_more_noise_at_higher_strength() {
    let moderate_params = Params {
        high_pass: false,
        attenuation: 6,
        ..Params::default()
    };
    let strong_params = Params {
        attenuation: 48,
        ..moderate_params
    };
    let mut moderate = Pipeline::new(moderate_params).unwrap();
    let mut strong = moderate.clone();
    let voice = speech();
    let mut seed = 8;
    let mut dry_power = 0.0;
    let mut moderate_power = 0.0;
    let mut strong_power = 0.0;
    let mut speech_power = 0.0;
    // Adapt on a speech/noise mixture, then measure a noise-only interval.
    for hop in 0..500 {
        let input = std::array::from_fn(|i| {
            let index = hop * HOP + i;
            let hiss = 0.026 * noise(&mut seed);
            if hop < 210 {
                voice[index % voice.len()] * 0.65 + hiss
            } else {
                hiss
            }
        });
        let (wet, _) = strong.process(&input, strong_params).unwrap();
        let (soft, _) = moderate.process(&input, moderate_params).unwrap();
        assert!(wet.iter().chain(&soft).all(|s| s.is_finite()));
        if (10..210).contains(&hop) {
            speech_power += powers(&wet);
        }
        if hop >= 350 {
            dry_power += powers(&input);
            moderate_power += powers(&soft);
            strong_power += powers(&wet);
        }
    }
    let moderate_db = 10.0 * (moderate_power / dry_power).log10();
    let strong_db = 10.0 * (strong_power / dry_power).log10();
    eprintln!(
        "DPDFNet-2 noise RMS difference: {moderate_db:.2} dB at 6 dB limit, {strong_db:.2} dB at 48 dB limit"
    );
    assert!(speech_power > 0.0);
    assert!(moderate_db < 0.0);
    assert!(strong_db < moderate_db);
}

#[test]
fn quiet_speech_survives_denoising_and_fixed_gain() {
    let speech = speech();
    let speech_rms = (powers(&speech) / speech.len() as f64).sqrt() as f32;
    let scale = 0.001 / speech_rms; // −60 dBFS
    let start = RATE / 3;
    let end = start + speech.len();
    let default = Params {
        output_gain_db: 12,
        ..Params::default()
    };
    let template = Pipeline::new(default).unwrap();

    for attenuation in [18, default.attenuation] {
        let params = Params {
            attenuation,
            ..default
        };
        let mut chain = template.clone();
        let mut output = Vec::new();
        for hop in 0..(end + DELAY_SAMPLES).div_ceil(HOP) {
            let input = std::array::from_fn(|i| {
                (hop * HOP + i)
                    .checked_sub(start)
                    .and_then(|index| speech.get(index))
                    .copied()
                    .unwrap_or_default()
                    * scale
            });
            let (block, _) = chain.process(&input, params).unwrap();
            output.extend(block);
        }
        let input_power = powers(&speech) * f64::from(scale).powi(2);
        let output_power = powers(&output[start + DELAY_SAMPLES..end + DELAY_SAMPLES]);
        let change = 10.0 * (output_power / input_power).log10();
        eprintln!("Quiet speech at {attenuation} dB strength: {change:+.1} dB");
        assert!(change.is_finite(), "Quiet speech did not reach the output");
    }
}

#[test]
fn chain_bypass_and_live_gain_changes_add_no_delay() {
    let bypass = Params {
        high_pass: false,
        denoise: false,
        ..Params::default()
    };
    let enabled = Params {
        output_gain_db: 6,
        ..bypass
    };
    for initial in [bypass, enabled] {
        let mut chain = Pipeline::new(initial).unwrap();
        let mut input = Vec::new();
        let mut output = Vec::new();
        for hop in 0..40 {
            let raw = tone(hop, 440.0, 0.15);
            let params = if (10..30).contains(&hop) {
                enabled
            } else {
                initial
            };
            input.extend(raw);
            output.extend(chain.process(&raw, params).unwrap().0);
            assert_eq!(chain.delay_samples(), 0);
        }
        for (&dry, &wet) in input.iter().zip(&output) {
            assert_eq!(dry.is_sign_positive(), wet.is_sign_positive());
        }
        assert!(output[1] > 0.0);
    }
}

#[test]
fn live_noise_reduction_switches_between_current_and_delayed_audio() {
    let on = Params {
        high_pass: false,
        ..Params::default()
    };
    for bypass in [
        Params {
            denoise: false,
            ..on
        },
        Params {
            attenuation: 0,
            ..on
        },
    ] {
        let mut chain = Pipeline::new(bypass).unwrap();
        let history = [0.125; HOP];
        let current = [0.25; HOP];
        for _ in 0..DELAY_SAMPLES / HOP {
            assert_eq!(chain.process(&history, bypass).unwrap().0, history);
        }
        assert_eq!(chain.delay_samples(), 0);

        let (entering, _) = chain.process(&current, on).unwrap();
        assert!(entering[0] > entering[HOP - 1]);
        assert_eq!(entering[HOP - 1], history[0]);
        assert_eq!(chain.delay_samples(), DELAY_SAMPLES);
        for _ in 0..20 {
            chain.process(&history, on).unwrap();
        }

        let (leaving, _) = chain.process(&current, bypass).unwrap();
        assert!(leaving.iter().all(|sample| sample.is_finite()));
        assert_eq!(leaving[HOP - 1], current[0]);
        assert_eq!(chain.delay_samples(), 0);
        assert_eq!(chain.process(&history, bypass).unwrap().0, history);
    }
}

#[test]
fn full_chain_retains_speech_and_removes_noise_during_pauses() {
    let params = Params::default();
    let mut chain = Pipeline::new(params).unwrap();
    let voice = speech();
    let mut seed = 0xacf8367a;
    let mut pause_input = 0.0;
    let mut pause_output = 0.0;
    let mut speech_input = 0.0;
    let mut speech_output = 0.0;
    let mut times = Vec::new();
    for hop in 0..900 {
        let raw = std::array::from_fn(|i| {
            let t = (hop * HOP + i) as f32 / RATE as f32;
            let speech_i = (hop * HOP + i).checked_sub(RATE / 2);
            let voiced = speech_i
                .and_then(|j| voice.get(j))
                .copied()
                .unwrap_or_default();
            voiced * 0.7 + 0.027 * noise(&mut seed) + 0.06 * (TAU * 30.0 * t).sin()
        });
        let start = Instant::now();
        let (clean, _) = chain.process(&raw, params).unwrap();
        times.push(start.elapsed().as_secs_f64());
        if (80..390).contains(&hop) {
            speech_input += powers(&raw);
            speech_output += powers(&clean);
        }
        if hop >= 550 {
            pause_input += powers(&raw);
            pause_output += powers(&clean);
        }
    }
    let speech_change = 10.0 * (speech_output / speech_input).log10();
    let pause_change = 10.0 * (pause_output.max(1e-8) / pause_input).log10();
    let mean_ms = times.iter().sum::<f64>() * 1000.0 / times.len() as f64;
    times.sort_by(f64::total_cmp);
    let p95 = 1000.0 * times[times.len() * 95 / 100];
    eprintln!(
        "Full chain: speech+noise RMS {speech_change:.1} dB, pause RMS {pause_change:.1} dB, DSP mean {mean_ms:.3} ms/hop, p95 {p95:.3} ms/hop"
    );
    assert!(speech_change.is_finite());
    assert!(pause_change < 0.0 && pause_change < speech_change);
}

#[test]
fn manual_output_gain_preserves_peak_protection() {
    let bypass = Params {
        high_pass: false,
        denoise: false,
        ..Params::default()
    };
    for gain_db in [-8, 12] {
        let params = Params {
            output_gain_db: gain_db,
            ..bypass
        };
        let mut chain = Pipeline::new(params).unwrap();
        for (hop, amplitude) in [0.01, 0.03].into_iter().enumerate() {
            let input = tone(hop, 440.0, amplitude);
            let output = chain.process(&input, params).unwrap().0;
            assert!((rms(&output) - rms(&input) - gain_db as f32).abs() < 0.1);
        }
    }

    let boosted = Params {
        output_gain_db: 24,
        ..bypass
    };
    let mut chain = Pipeline::new(boosted).unwrap();
    let strong = tone(0, 440.0, 0.99);
    let (limited, _) = chain.process(&strong, boosted).unwrap();
    assert!(limited.iter().all(|sample| sample.abs() <= 0.892));
    assert!(limited.iter().any(|sample| sample.abs() > 0.80));
}

#[test]
fn live_cutoff_changes_reject_dc_and_limit_transients() {
    let mut dc = HighPass::new(40.0);
    for _ in 0..20 {
        dc.process(&mut [0.2; HOP]);
    }
    for cutoff in [200.0, 40.0, 80.0] {
        let mut constant = [0.2; HOP];
        dc.set_cutoff(cutoff);
        dc.process(&mut constant);
        assert!(constant.iter().all(|sample| sample.abs() < 1e-6));
    }

    // Orthogonal phases bound the peak at any starting phase of the tone.
    for (hz, limit) in [(100.0, 1.04), (150.0, 1.03), (500.0, 1.01), (1_300.0, 1.01)] {
        let mut sin = HighPass::new(200.0);
        let mut cos = sin.clone();
        let mut peak = 0.0_f32;
        for hop in 0..20 {
            if hop == 10 {
                sin.set_cutoff(40.0);
                cos.set_cutoff(40.0);
            }
            let phase = |i| std::f64::consts::TAU * hz * (hop * HOP + i) as f64 / RATE as f64;
            let mut s = std::array::from_fn(|i| phase(i).sin() as f32);
            let mut c = std::array::from_fn(|i| phase(i).cos() as f32);
            sin.process(&mut s);
            cos.process(&mut c);
            if hop >= 10 {
                for (a, b) in s.into_iter().zip(c) {
                    peak = peak.max(a.hypot(b));
                }
            }
        }
        eprintln!("200 to 40 Hz at {hz} Hz, peak {peak:.4}");
        assert!(peak < limit);
    }
}
