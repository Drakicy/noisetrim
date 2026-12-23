use anyhow::Result;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

pub(crate) fn sinc_parameters() -> SincInterpolationParameters {
    SincInterpolationParameters {
        sinc_len: 96,
        f_cutoff: 0.92,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    }
}

pub struct Converter {
    inner: SincFixedIn<f32>,
    output: Vec<f32>,
}

impl Converter {
    pub fn new(input_rate: usize, output_rate: usize, chunk: usize) -> Result<Self> {
        let inner = SincFixedIn::new(
            output_rate as f64 / input_rate as f64,
            1.01,
            sinc_parameters(),
            chunk,
            1,
        )?;
        let output = vec![0.0; inner.output_frames_max()];
        Ok(Self { inner, output })
    }

    pub fn run(&mut self, input: &[f32]) -> Result<&[f32]> {
        let (_, written) = self.inner.process_into_buffer(
            &[input],
            std::slice::from_mut(&mut self.output),
            None,
        )?;
        Ok(&self.output[..written])
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn trim(&mut self, relative: f64) -> Result<()> {
        self.inner.set_resample_ratio_relative(relative, true)?;
        Ok(())
    }
}

pub struct Drift {
    average_error_seconds: f64,
}

impl Drift {
    pub fn new() -> Self {
        Self {
            average_error_seconds: 0.0,
        }
    }

    pub fn trim(&mut self, queued: usize, target: usize, rate: usize) -> f64 {
        let error = (queued as f64 - target as f64) / rate as f64;
        self.average_error_seconds += 0.02 * (error - self.average_error_seconds);
        1.0 - (0.12 * self.average_error_seconds).clamp(-0.002, 0.002)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_stays_bounded_with_independent_clocks() {
        let rate = 48_000;
        let target = rate / 40;
        for ppm in [-350.0, 350.0] {
            let mut drift = Drift::new();
            let mut queued = target as f64;
            for _ in 0..60_000 {
                let ratio = drift.trim(queued as usize, target, rate);
                queued += 480.0 * (ratio - (1.0 + ppm / 1e6));
                assert!((720.0..1_680.0).contains(&queued), "{queued}");
            }
            assert!((queued - target as f64).abs() < 150.0);
        }
    }

    #[test]
    fn converts_44100_to_48000_in_fixed_chunks() {
        let mut resampler = Converter::new(44_100, 48_000, 441).unwrap();
        let mut total = 0;
        for _ in 0..100 {
            let samples = resampler.run(&[0.3; 441]).unwrap();
            assert!(samples.iter().all(|sample| sample.is_finite()));
            total += samples.len();
        }
        assert!((47_900..=48_000).contains(&total), "{total}");
    }
}
