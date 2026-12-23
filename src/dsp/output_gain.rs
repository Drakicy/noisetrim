use super::{Frame, HOP, RATE};

const PEAK_CEILING: f32 = 0.891_250_9; // −1 dBFS
const ATTACK: usize = RATE * 2 / 1_000;

#[derive(Clone)]
pub(super) struct OutputGain {
    db: i32,
    gain: f32,
    peak_gain: f32,
}

impl OutputGain {
    pub(super) fn new(db: i32) -> Self {
        Self {
            db,
            gain: gain_factor(db),
            peak_gain: 1.0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.peak_gain = 1.0;
    }

    pub(super) fn apply(&mut self, mut frame: Frame, db: i32) -> Frame {
        if self.db != db {
            let next_gain = gain_factor(db);
            ramp(&mut frame, self.gain, next_gain);
            self.db = db;
            self.gain = next_gain;
        } else if db != 0 {
            for sample in &mut frame {
                *sample *= self.gain;
            }
        }

        let peak = frame.iter().map(|sample| sample.abs()).fold(0.0, f32::max);
        let limit = (PEAK_CEILING / peak).min(1.0);
        if limit < self.peak_gain {
            attack(&mut frame, self.peak_gain);
            self.peak_gain = limit;
        } else if self.peak_gain < 1.0 {
            let end = (self.peak_gain + (1.0 - self.peak_gain) * 0.1).min(limit);
            ramp(&mut frame, self.peak_gain, end);
            self.peak_gain = end;
        }
        frame
    }
}

// Only look ahead inside the block already in hand. Follow each new peak
// without turning down the entire block for a transient near its end.
fn attack(frame: &mut Frame, start: f32) {
    let mut ceiling = start;
    let limits = frame.map(|sample| {
        ceiling = ceiling.min(PEAK_CEILING / sample.abs());
        ceiling
    });
    let mut gain = start;
    let mut step = 0.0;
    for (i, (sample, limit)) in frame.iter_mut().zip(limits).enumerate().rev() {
        if limit < gain {
            gain = limit;
            // Shorten the attack for peaks in the first 2 ms.
            step = (start - limit) / i.clamp(1, ATTACK) as f32;
        }
        *sample *= gain;
        gain = (gain + step).min(start);
    }
}

fn gain_factor(db: i32) -> f32 {
    10.0_f32.powf(db as f32 / 20.0)
}

fn ramp(frame: &mut Frame, start: f32, end: f32) {
    let step = (end - start) / HOP as f32;
    for (index, sample) in frame.iter_mut().enumerate() {
        *sample *= start + step * (index + 1) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_late_peak_leaves_the_start_of_the_block_alone() {
        let mut output = OutputGain::new(0);
        let mut block = [0.2; HOP];
        block[HOP - 1] = -2.0;
        let limited = output.apply(block, 0);
        assert_eq!(limited[..HOP - ATTACK - 1], block[..HOP - ATTACK - 1]);
        assert!((limited[HOP - 1] + PEAK_CEILING).abs() < 1e-6);
        for pair in limited[..HOP - 1].windows(2) {
            assert!((0.0..0.002).contains(&(pair[0] - pair[1])));
        }
        let recovery = output.apply([0.2; HOP], 0);
        assert!((limited[HOP - 2] - recovery[0]).abs() < 0.002);
        assert!(recovery[0] < recovery[HOP - 1] && recovery[HOP - 1] < 0.2);
    }

    #[test]
    fn multiple_peaks_respect_the_ceiling_at_every_position() {
        for i in 0..HOP {
            let mut output = OutputGain::new(0);
            let mut block = [0.01; HOP];
            block[i] = -1.;
            block[HOP - 1] = 3.;
            let limited = output.apply(block, 0);
            if i + ATTACK < HOP - 1 {
                assert!((limited[i] + PEAK_CEILING).abs() < 1e-6);
            }
            if i > 0 {
                assert!((limited[0] - block[0]).abs() < 1e-6);
            }
            for frame in [limited, output.apply(block, 24), output.apply(block, -24)] {
                assert!(frame.iter().all(|v| v.abs() <= PEAK_CEILING + 1e-6));
            }
        }
    }
}
