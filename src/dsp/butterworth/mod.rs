//! Second-order Butterworth high-pass with trapezoidal integrators.

use std::f64::consts::{PI, SQRT_2};

use super::{Frame, HOP, RATE};

#[derive(Clone)]
pub struct HighPass {
    cutoff: f32,
    tuning: f64,
    target: f64,
    band: f64,
    low: f64,
}

impl HighPass {
    pub fn new(cutoff: f32) -> Self {
        let mut filter = Self {
            cutoff: 0.0,
            tuning: 0.0,
            target: 0.0,
            band: 0.0,
            low: 0.0,
        };
        filter.set_cutoff(cutoff);
        filter.tuning = filter.target;
        filter
    }

    pub fn set_cutoff(&mut self, cutoff: f32) {
        let cutoff = super::finite_or(cutoff, 80.0).clamp(40.0, 200.0);
        if cutoff != self.cutoff {
            self.cutoff = cutoff;
            self.target = (PI * f64::from(cutoff) / RATE as f64).tan();
        }
    }

    pub(super) fn clear(&mut self) {
        self.band = 0.0;
        self.low = 0.0;
        self.tuning = self.target;
    }

    pub fn process(&mut self, frame: &mut Frame) {
        // Keep the integrators continuous. Small adjustments finish in one
        // hop. Limit larger sweeps to a 4:3 frequency ratio per hop so the
        // stored low-frequency energy cannot produce a loud transient.
        let next = self.target.clamp(self.tuning * 0.75, self.tuning / 0.75);
        let step = (next - self.tuning) / HOP as f64;
        let mut gain = normalization(self.tuning);
        for sample in frame {
            if step != 0.0 {
                self.tuning += step;
                gain = normalization(self.tuning);
            }
            let g = self.tuning;
            let high = (f64::from(*sample) - (SQRT_2 + g) * self.band - self.low) * gain;
            let delta = g * high;
            self.low += 2.0 * g * (self.band + delta);
            self.band += 2.0 * delta;
            *sample = high as f32;
        }
        self.tuning = next;
        // Keep the filter out of the denormal range during digital silence.
        for state in [&mut self.band, &mut self.low] {
            if state.abs() < 1e-20 {
                *state = 0.0;
            }
        }
    }
}

fn normalization(g: f64) -> f64 {
    (1.0 + g * (SQRT_2 + g)).recip()
}
