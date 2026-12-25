//! Reject a delayed copy of the user's own microphone in a playback monitor.
//! Periodic speech can produce convincing correlation peaks in both directions.

use super::{Aligner, HISTORY, SIZE, WINDOW};
const _: () = assert!(HISTORY >= super::MAX_LAG + WINDOW);

impl Aligner {
    // When the speaker is also playing the call, the microphone may contain
    // both signals. Project out the later copy of the microphone before
    // checking the old, positive acoustic delay. Keep the original energies
    // in the denominator so a nearly silent residual cannot look convincing.
    fn directions(&self, delay: usize) -> (f32, f32) {
        let render = &self.render[self.scan_side];
        let first = self.write + HISTORY - WINDOW;
        let mut last_mic = self.mic[0];
        let mut last_copy = render[(first + delay) % HISTORY];
        let mut last_speaker = render[(first - self.speaker_lag) % HISTORY];
        let (mut xx, mut yy, mut zz) = (0., 0., 0.);
        let (mut xy, mut xz, mut yz) = (0., 0., 0.);
        for (i, &mic) in self.mic[..WINDOW - delay].iter().enumerate().skip(1) {
            let copy = render[(first + i + delay) % HISTORY];
            let speaker = render[(first + i - self.speaker_lag) % HISTORY];
            let x = mic - 0.98 * last_mic;
            let y = copy - 0.98 * last_copy;
            let z = speaker - 0.98 * last_speaker;
            last_mic = mic;
            last_copy = copy;
            last_speaker = speaker;
            xx += x * x;
            yy += y * y;
            zz += z * z;
            xy += x * y;
            xz += x * z;
            yz += y * z;
        }
        let reverse = xy.abs() / (xx * yy + 1e-14).sqrt();
        let forward = (xz - xy * yz / (yy + 1e-14)).abs() / (xx * zz + 1e-14).sqrt();
        (reverse, forward)
    }

    pub(super) fn detect_monitor(&self, positive: f32, rms: f32) -> Option<usize> {
        // Only the recent scan borders zero lag. Skip eight samples to
        // tolerate rounding and group delay. Keep at least 20 ms of actual
        // overlap when checking a candidate from the circular correlation.
        let mut peak = None;
        if self.scan == 0 {
            let mut best = (1.3 * positive).max(0.010).max(8. * rms);
            let lags = &self.fft.time[SIZE - WINDOW..SIZE - WINDOW / 8];
            for (i, &sample) in lags.iter().enumerate().skip(8) {
                if sample.abs() > best {
                    best = sample.abs();
                    peak = Some(i);
                }
            }
        }
        // Verify a new delay before using it. Keep testing the known delay
        // on older scans, with a lower release threshold for quiet speech.
        for (candidate, threshold) in [(peak, 0.45), (self.monitor_delay, 0.36)] {
            if let Some(delay) = candidate {
                let (copy, speaker) = self.directions(delay);
                if copy > threshold {
                    if self.corroborated && speaker > 0.075 {
                        return None;
                    }
                    return Some(delay);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HOP, MAX_LAG};
    use super::*;

    #[test]
    fn separate_a_monitored_mic_from_a_real_speaker_on_the_same_channel() {
        let mut a = Aligner::new();
        // Force wrap-around at both ends of the history.
        a.write = 17;
        let copy = HOP / 3;
        let mut seed = 193;
        let mut noise = || {
            seed = 1664525_u32.wrapping_mul(seed).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32 - 0.5
        };
        let local = std::array::from_fn::<_, WINDOW, _>(|_| noise());
        let first = a.write + HISTORY - WINDOW;
        a.render[0].fill_with(|| 0.25 * noise());
        for (i, &sample) in local.iter().enumerate() {
            a.render[0][(first + i + copy) % HISTORY] += sample;
        }
        a.corroborated = true;
        a.fft.time[SIZE - WINDOW + copy] = 0.5;
        for lag in [HOP / 10, 9 * HOP, MAX_LAG] {
            a.speaker_lag = lag;
            a.mic.copy_from_slice(&local);
            assert_eq!(a.detect_monitor(0.1, 0.003), Some(copy));
            for (i, sample) in a.mic.iter_mut().enumerate() {
                *sample += 0.6 * a.render[0][(first + i - lag) % HISTORY];
            }
            assert_eq!(a.detect_monitor(0.1, 0.003), None);
        }
        a.monitor_delay = Some(copy);
        assert_eq!(a.hold(4 * HOP, 4 * HOP, false), 0);
        a.capture_gap();
        assert_eq!(a.monitor_delay, None);
    }
}
