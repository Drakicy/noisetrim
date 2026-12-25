//! Keep capture time independent of the playback device. A late echo
//! correction replaces samples at their original microphone positions.
use super::super::EchoFrame;
use super::super::{Frame, HOP, MAX_ECHO_HOLD, echo::Speech};

const FRAMES: usize = MAX_ECHO_HOLD.div_ceil(HOP) + 2;
const LENGTH: usize = FRAMES * HOP;

#[derive(Clone)]
pub(crate) struct History {
    microphone: Box<[f32]>,
    cleaned: Box<[f32]>,
    speech: [Option<Speech>; FRAMES],
}

impl History {
    pub fn new() -> Self {
        Self {
            microphone: vec![0.; LENGTH].into_boxed_slice(),
            cleaned: vec![0.; LENGTH].into_boxed_slice(),
            speech: [None; FRAMES],
        }
    }

    pub fn clear(&mut self) {
        self.microphone.fill(0.);
        self.cleaned.fill(0.);
        self.speech.fill(None);
    }

    pub fn push(&mut self, current: &Frame, echo: Option<&EchoFrame>) {
        for channel in [&mut self.microphone, &mut self.cleaned] {
            channel.copy_within(HOP.., 0);
            channel[LENGTH - HOP..].copy_from_slice(current);
        }
        self.speech.rotate_right(1);
        self.speech[0] = None;
        if let Some(frame) = echo {
            let from = LENGTH - HOP - frame.alignment;
            self.speech[frame.alignment.div_ceil(HOP)] = frame.hint;
            for i in 0..HOP {
                let x = self.microphone[from + i];
                // The AEC-only dry path may be crossfading between delays.
                // Transfer just the correction in that case, never the shift.
                self.cleaned[from + i] = if x == frame.input[i] {
                    frame.output[i]
                } else {
                    x + (frame.output[i] - frame.input[i])
                };
            }
        }
    }

    pub fn microphone(&self, age: usize) -> &Frame {
        self.microphone[LENGTH - HOP - age..LENGTH - age]
            .try_into()
            .unwrap()
    }

    pub fn cleaned(&self, age: usize) -> &Frame {
        self.cleaned[LENGTH - HOP - age..LENGTH - age]
            .try_into()
            .unwrap()
    }

    pub fn speech(&self, age: usize) -> Option<Speech> {
        self.speech[age.div_ceil(HOP)]
    }
}
