//! Put capture packets on a common monotonic clock before they enter the queues.
//! A stream's own epoch is private. Only the age of a CPAL packet is portable.
use std::time::{Duration, Instant};

use anyhow::Result;
use rtrb::Consumer;

#[derive(Debug, Clone, Copy)]
pub(super) struct Sample {
    pub value: f32,
    pub side: f32,
    start: Instant,
    offset: u32,
}

impl Sample {
    pub fn new(value: f32, start: Instant, offset: usize) -> Self {
        Self {
            value,
            side: 0.,
            start,
            offset: offset as u32,
        }
    }

    pub fn time(self, rate: usize) -> Instant {
        self.start + duration(self.offset as usize, rate)
    }
}

pub(super) fn duration(frames: usize, rate: usize) -> Duration {
    Duration::from_secs_f64(frames as f64 / rate as f64)
}

pub(super) fn age(info: &cpal::InputCallbackInfo) -> Option<Duration> {
    let stamp = info.timestamp();
    stamp.callback.checked_duration_since(stamp.capture)
}

pub(super) fn seconds(a: Instant, b: Instant) -> f64 {
    if a >= b {
        (a - b).as_secs_f64()
    } else {
        -(b - a).as_secs_f64()
    }
}

/// Follow the device sample count through short callback bursts. Correct the
/// phase slowly so OS scheduling jitter does not modulate the resample ratio.
#[derive(Default)]
pub(super) struct PacketClock {
    next: Option<Instant>,
    disagreement: f64,
    late_since: Option<Instant>,
}

impl PacketClock {
    pub fn start(&mut self, now: Instant, age: Option<Duration>, packet: Duration) -> Instant {
        let age = age
            .filter(|&d| d >= packet / 2 && d <= Duration::from_millis(250))
            .unwrap_or(packet);
        let measured = now.checked_sub(age).unwrap_or(now);
        let first = if let Some(next) = self.next {
            let error = seconds(measured, next);
            // A stale latency report can place a packet too far in the past.
            // Count disagreeing samples so many tiny callbacks cannot force
            // a reset. Recover faster when samples were actually lost. In
            // that case the clock stays late even after a burst has drained.
            if error.abs() <= 0.032 || self.disagreement * error < 0. {
                self.disagreement = 0.;
            }
            if error.abs() > 0.032 {
                self.disagreement += packet.as_secs_f64() * error.signum();
            }
            let lost = if error > 0.032 {
                let since = *self.late_since.get_or_insert(now);
                now.saturating_duration_since(since) >= Duration::from_millis(60)
            } else {
                self.late_since = None;
                false
            };
            if error > 0.15 || lost || self.disagreement.abs() >= 0.75 {
                self.disagreement = 0.;
                self.late_since = None;
                measured
            } else {
                let step = packet.as_secs_f64() * 0.00055;
                let offset = (error * 0.01).clamp(-step, step);
                let delta = Duration::from_secs_f64(offset.abs());
                if offset >= 0. {
                    next + delta
                } else {
                    next - delta
                }
            }
        } else {
            measured
        };
        self.next = Some(first + packet);
        first
    }
}

pub(super) fn read(
    queue: &mut Consumer<Sample>,
    values: &mut [f32],
    rate: usize,
) -> Result<Instant> {
    read_channels(queue, values, None, rate)
}

pub(super) fn read_channels(
    queue: &mut Consumer<Sample>,
    values: &mut [f32],
    side: Option<&mut [f32]>,
    rate: usize,
) -> Result<Instant> {
    let chunk = queue.read_chunk(values.len())?;
    let (a, b) = chunk.as_slices();
    let mut samples = a.iter().chain(b);
    let at = samples
        .clone()
        .next()
        .expect("nonempty audio block")
        .time(rate);
    if let Some(side) = side {
        for (out, sample) in side.iter_mut().zip(samples.clone()) {
            *out = sample.side;
        }
    }
    for (out, sample) in values.iter_mut().zip(&mut samples) {
        *out = sample.value;
    }
    chunk.commit_all();
    Ok(at)
}

/// A dropped packet may be *inside* the next block. Never splice audio on
/// opposite sides of the discontinuity into a single resampler input.
pub(super) fn discard_gap(
    queue: &mut Consumer<Sample>,
    count: usize,
    rate: usize,
) -> Result<usize> {
    let chunk = queue.read_chunk(count)?;
    let (a, b) = chunk.as_slices();
    let mut samples = a.iter().chain(b);
    let Some(first) = samples.next().map(|s| s.time(rate)) else {
        return Ok(0);
    };
    let Some(last) = samples.clone().next_back() else {
        return Ok(0);
    };
    if (seconds(last.time(rate), first) - (count - 1) as f64 / rate as f64).abs() < 0.001 {
        return Ok(0);
    }
    let mut prev = first;
    let mut discard = 0;
    for (i, s) in samples.enumerate() {
        let at = s.time(rate);
        if (seconds(at, prev) - 1. / rate as f64).abs() >= 0.001 {
            discard = i + 1;
        }
        prev = at;
    }
    chunk.commit(discard);
    Ok(discard)
}

/// SincFixedIn can return a short first packet and alternate between
/// different output lengths. Count converted samples to put each packet on
/// the input timeline, including a partial hop carried over to the next tick.
#[derive(Default)]
pub(super) struct CaptureClock {
    next: Option<Instant>,
    pending: f64,
}

impl CaptureClock {
    pub fn gap_seconds(&self, at: Instant) -> f64 {
        self.next.map_or(0., |next| seconds(at, next).abs())
    }
    pub fn convert(
        &mut self,
        at: Instant,
        consumed: usize,
        rate: usize,
        produced: usize,
    ) -> Instant {
        let first = if self.pending >= 0. {
            at.checked_sub(Duration::from_secs_f64(self.pending))
                .unwrap_or(at)
        } else {
            at + Duration::from_secs_f64(-self.pending)
        };
        self.pending += consumed as f64 / rate as f64 - produced as f64 / super::RATE as f64;
        self.next = Some(at + duration(consumed, rate));
        first
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtrb::RingBuffer;

    #[test]
    fn timestamp_age_cancels_bursty_delivery_and_rejects_bad_epochs() {
        let start = Instant::now();
        let hop = Duration::from_millis(10);
        let mut clock = PacketClock::default();
        for n in 0..300u32 {
            let at = start + hop * n;
            let latency = Duration::from_millis([28, 18, 11][n as usize % 3]);
            assert_eq!(clock.start(at + latency, Some(latency), hop), at);
        }
        let fresh = start + Duration::from_secs(8);
        assert_eq!(clock.start(fresh + hop, Some(Duration::MAX), hop), fresh);
        assert_eq!(clock.start(fresh + 2 * hop, None, hop), fresh + hop);
    }

    #[test]
    fn jitter_is_filtered_but_a_real_restart_reanchors_the_clock() {
        let t = Instant::now();
        let mut clock = PacketClock::default();
        let packet = Duration::from_millis(10);
        assert_eq!(clock.start(t + packet, None, packet), t);
        let at = clock.start(t + packet * 3, None, packet);
        assert!(seconds(at, t + packet).abs() < 0.00004);
        let after = t + packet * 25;
        assert_eq!(clock.start(after + packet, None, packet), after);
    }

    #[test]
    fn a_late_burst_drains_but_lost_samples_reanchor_promptly() {
        let start = Instant::now();
        let hop = Duration::from_millis(10);
        let mut clock = PacketClock::default();
        assert_eq!(clock.start(start + hop, None, hop), start);
        // Twelve packets arrive together. Counting only delivered samples
        // would mistake the first few late callbacks for a permanent gap.
        for n in 1..=12 {
            let at = clock.start(start + 13 * hop, None, hop);
            assert!(seconds(at, start + n * hop).abs() < 0.0001);
        }
        // Five packets are lost. Subsequent deliveries are regularly spaced.
        // Within 60 ms they must be back on the actual capture timeline.
        for n in 18..=25 {
            let expected = start + n * hop;
            let at = clock.start(expected + hop, None, hop);
            if n >= 24 {
                assert_eq!(at, expected);
            }
        }
    }

    #[test]
    fn noisy_latency_reports_cannot_repeatedly_jump_the_timeline() {
        let start = Instant::now();
        let packet = Duration::from_micros(2500);
        let mut clock = PacketClock::default();
        for n in 0..800u32 {
            let at = start + packet * n;
            let latency = if n % 100 >= 60 {
                Duration::from_millis(52)
            } else {
                packet
            };
            let t = clock.start(at + packet, Some(latency), packet);
            assert!(seconds(t, at).abs() < 0.001);
        }
    }

    #[test]
    fn discards_only_the_pre_gap_tail_even_on_ring_wrap() -> Result<()> {
        let t = Instant::now();
        let (mut tx, mut rx) = RingBuffer::new(8);
        let a = Sample::new(1., t, 0);
        tx.push_entire_slice(&[a; 5])?;
        rx.read_chunk(5)?.commit_all();
        for i in [0, 1, 2, 1000, 1001, 1002, 1003, 1004] {
            tx.push(Sample::new(i as f32, t, i))?;
        }
        assert_eq!(discard_gap(&mut rx, 8, 48000)?, 3);
        assert_eq!(rx.slots(), 5);
        assert_eq!(discard_gap(&mut rx, 5, 48000)?, 0);
        let mut data = [0.; 5];
        assert_eq!(read(&mut rx, &mut data, 48000)?, t + duration(1000, 48000));
        assert_eq!(data, [1000., 1001., 1002., 1003., 1004.]);
        Ok(())
    }

    #[test]
    fn short_resampler_packet_keeps_the_48k_sample_timeline() -> Result<()> {
        use crate::resample::Converter;
        for rate in [16_000, 22_050, 44_100, 96_000] {
            let size = rate / 100;
            let mut converter = Converter::new(rate, 48_000, size)?;
            let mut clock = CaptureClock::default();
            let start = Instant::now();
            let mut n = 0;
            let mut maximum = 0.;
            let mut peak = 0;
            for k in 0..50 {
                let mut packet = vec![0.; size];
                if k == 15 {
                    packet[50] = 1.;
                }
                let at = start + duration(k * size, rate);
                assert!(clock.gap_seconds(at) <= 0.002);
                let out = converter.run(&packet)?;
                let begin = clock.convert(at, size, rate, out.len());
                assert!(seconds(begin, start + duration(n, 48_000)).abs() < 1e-8);
                for (i, &sample) in out.iter().enumerate() {
                    if sample.abs() > maximum {
                        maximum = sample.abs();
                        peak = n + i;
                    }
                }
                n += out.len();
            }
            let expected = ((15 * size + 50) as f64 * 48_000. / rate as f64).round() as usize;
            assert!(
                peak.abs_diff(expected) <= 3,
                "{rate} Hz, impulse {peak}, expected {expected}"
            );
            assert!(clock.gap_seconds(start + Duration::from_secs(2)) > 1.);
        }
        Ok(())
    }
}
