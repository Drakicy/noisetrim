//! All work buffers and plans are created once, outside process().
use anyhow::Result;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

pub(super) struct Fft {
    analysis: Arc<dyn RealToComplex<f32>>,
    synthesis: Arc<dyn ComplexToReal<f32>>,
    pub time: Box<[f32]>,
    pub bins: Box<[Complex32]>,
    scratch: Box<[Complex32]>,
}

impl Fft {
    pub fn new(len: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let analysis = planner.plan_fft_forward(len);
        let synthesis = planner.plan_fft_inverse(len);
        let scratch =
            vec![Complex32::default(); analysis.get_scratch_len().max(synthesis.get_scratch_len())]
                .into_boxed_slice();
        Self {
            analysis,
            synthesis,
            time: vec![0.; len].into_boxed_slice(),
            bins: vec![Complex32::default(); len / 2 + 1].into_boxed_slice(),
            scratch,
        }
    }
    pub fn forward(&mut self) -> Result<()> {
        self.analysis
            .process_with_scratch(&mut self.time, &mut self.bins, &mut self.scratch)?;
        Ok(())
    }
    pub fn inverse(&mut self) -> Result<()> {
        self.bins[0].im = 0.;
        self.bins.last_mut().unwrap().im = 0.;
        self.synthesis
            .process_with_scratch(&mut self.bins, &mut self.time, &mut self.scratch)?;
        let scale = 1. / self.time.len() as f32;
        for v in &mut self.time {
            *v *= scale;
        }
        Ok(())
    }
}
