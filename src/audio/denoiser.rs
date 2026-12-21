use std::{
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use anyhow::{Context, Result, bail};

use crate::dsp::{Denoiser, Params};

/// Keep a pristine model for new capture streams in this session.
pub(super) enum DenoiserPreparation {
    Deferred,
    Loading(Receiver<Result<Box<Denoiser>>>),
    Ready(Box<Denoiser>),
}

impl DenoiserPreparation {
    pub(super) fn new(params: Params) -> Result<Self> {
        if params.denoise_enabled() {
            Ok(Self::Ready(Box::new(Denoiser::new()?)))
        } else {
            Ok(Self::Deferred)
        }
    }

    pub(super) fn for_capture(&self) -> Option<Box<Denoiser>> {
        match self {
            Self::Ready(model) => Some(model.clone()),
            Self::Deferred | Self::Loading(_) => None,
        }
    }

    /// Return the model once to a running capture when a live enable finishes loading.
    pub(super) fn update(&mut self, params: Params) -> Result<Option<Box<Denoiser>>> {
        if !params.denoise_enabled() {
            return Ok(None);
        }
        match self {
            Self::Deferred => {
                let (send, receive) = mpsc::channel();
                thread::Builder::new()
                    .name("noisetrim-denoiser".into())
                    .spawn(move || {
                        let _ = send.send(Denoiser::new().map(Box::new));
                    })
                    .context("Start preparing the noise reduction model")?;
                *self = Self::Loading(receive);
            }
            Self::Loading(receive) => match receive.try_recv() {
                Ok(result) => {
                    let model = result.context("Prepare the noise reduction model")?;
                    let capture = model.clone();
                    *self = Self::Ready(model);
                    return Ok(Some(capture));
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    bail!("The noise reduction model worker stopped")
                }
            },
            Self::Ready(_) => {}
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::dsp::{DELAY_SAMPLES, HOP, Pipeline};

    #[test]
    fn bypasses_the_model_at_startup_and_during_live_preparation() -> Result<()> {
        let off = Params {
            denoise: false,
            high_pass: false,
            ..Params::default()
        };
        let zero = Params {
            denoise: true,
            attenuation: 0,
            ..off
        };
        for params in [off, zero] {
            let mut preparation = DenoiserPreparation::new(params)?;
            assert!(preparation.update(params)?.is_none());
            assert!(matches!(preparation, DenoiserPreparation::Deferred));
        }

        let mut preparation = DenoiserPreparation::new(off)?;
        let mut pipeline = Pipeline::with_denoiser(off, preparation.for_capture());
        let input = [0.125; HOP];
        assert_eq!(pipeline.process(&input, off)?.0, input);
        assert_eq!(pipeline.delay_samples(), 0);

        let on = Params {
            denoise: true,
            ..off
        };
        assert!(preparation.update(on)?.is_none());
        assert!(matches!(preparation, DenoiserPreparation::Loading(_)));
        assert_eq!(pipeline.process(&input, on)?.0, input);
        assert_eq!(pipeline.delay_samples(), 0);
        assert!(preparation.update(off)?.is_none());

        let deadline = Instant::now() + Duration::from_secs(30);
        let model = loop {
            if let Some(model) = preparation.update(on)? {
                break model;
            }
            assert!(
                Instant::now() < deadline,
                "The model did not finish loading"
            );
            thread::sleep(Duration::from_millis(5));
        };
        pipeline.set_denoiser(model);
        let (output, _) = pipeline.process(&input, on)?;
        assert!(output[0] > output[HOP - 1]);
        assert_eq!(output[HOP - 1], 0.0);
        assert_eq!(pipeline.delay_samples(), DELAY_SAMPLES);
        let mut enhanced = false;
        for hop in 0..40 {
            let (output, _) = pipeline.process(&input, on)?;
            assert!(output.iter().all(|sample| sample.is_finite()));
            if hop >= 20 {
                enhanced |= output != input;
            }
        }
        assert!(enhanced, "Noise reduction did not take effect");
        assert!(preparation.update(on)?.is_none());
        assert!(preparation.for_capture().is_some());
        Ok(())
    }
}
