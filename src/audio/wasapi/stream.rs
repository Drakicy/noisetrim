use std::{
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr, slice,
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use cpal::{DeviceId, HostId, StreamConfig};
use windows::{
    Win32::{
        Foundation::{HANDLE, WAIT_OBJECT_0},
        Media::Audio::{
            AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR,
            AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, IAudioCaptureClient,
            IAudioClient, IAudioClient3, IAudioClock, IAudioRenderClient, IMMDeviceEnumerator,
            MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
        },
        System::{
            Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree},
            Threading::{
                AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW,
                INFINITE, SetEvent, WaitForMultipleObjects,
            },
        },
    },
    core::{GUID, HSTRING, Interface, PCWSTR, w},
};

use super::ComApartment;
use crate::dsp::RATE;

#[derive(Clone, Copy)]
pub(in crate::audio) enum Direction {
    Capture,
    Playback,
}

impl Direction {
    fn label(self) -> &'static str {
        match self {
            Self::Capture => "Microphone",
            Self::Playback => "Output",
        }
    }
}

type Capture = Box<dyn FnMut(&[f32], Option<Duration>) + Send>;
type Playback = Box<dyn FnMut(&mut [f32]) + Send>;

enum Callback {
    Capture(Capture),
    Playback(Playback),
}

/// Event-driven shared WASAPI at the shortest supported period, with a
/// 20 ms endpoint buffer for drivers that only offer the standard period.
pub(in crate::audio) struct LowLatencyStream {
    period: usize,
    stop: OwnedHandle,
    install: Option<SyncSender<Callback>>,
    worker: Option<JoinHandle<()>>,
}

impl LowLatencyStream {
    pub fn open(
        id: DeviceId,
        config: &StreamConfig,
        direction: Direction,
        errors: SyncSender<anyhow::Error>,
    ) -> Option<Self> {
        if id.host() != HostId::Wasapi || config.sample_rate as usize != RATE {
            return None;
        }
        let stop = event(true).ok()?;
        let worker_stop = stop.try_clone().ok()?;
        let channels = config.channels;
        let (ready, period) = mpsc::sync_channel(0);
        let (install, callback) = mpsc::sync_channel(0);
        let worker = thread::Builder::new()
            .name(format!("noisetrim-wasapi-{}", direction.label()))
            .spawn(move || {
                let Ok(_apartment) = ComApartment::new() else {
                    return;
                };
                let Ok(device) = EndpointStream::open(&id, channels, direction) else {
                    return;
                };
                if ready.send(device.period as usize).is_err() {
                    return;
                }
                if let Ok(callback) = callback.recv()
                    && let Err(error) = device.run(callback, &worker_stop)
                {
                    let _ = errors.try_send(error.context(direction.label()));
                }
            })
            .ok()?;
        match period.recv() {
            Ok(period) => Some(Self {
                period,
                stop,
                install: Some(install),
                worker: Some(worker),
            }),
            Err(_) => {
                let _ = worker.join();
                None
            }
        }
    }

    pub fn period(&self) -> usize {
        self.period
    }

    pub fn capture(
        mut self,
        callback: impl FnMut(&[f32], Option<Duration>) + Send + 'static,
    ) -> Result<Self> {
        self.install(Callback::Capture(Box::new(callback)))?;
        Ok(self)
    }

    pub fn playback(mut self, callback: impl FnMut(&mut [f32]) + Send + 'static) -> Result<Self> {
        self.install(Callback::Playback(Box::new(callback)))?;
        Ok(self)
    }

    fn install(&mut self, callback: Callback) -> Result<()> {
        self.install
            .take()
            .context("Audio callback already installed")?
            .send(callback)
            .map_err(|_| anyhow::anyhow!("Low-latency audio thread exited"))
    }
}

impl Drop for LowLatencyStream {
    fn drop(&mut self) {
        drop(self.install.take());
        let _ = unsafe { SetEvent(handle(&self.stop)) };
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

enum Service {
    Capture(IAudioCaptureClient),
    Playback(IAudioRenderClient),
}

struct EndpointStream {
    client: IAudioClient,
    service: Service,
    ready: OwnedHandle,
    period: u32,
    frames: u32,
    channels: usize,
}

impl EndpointStream {
    fn open(id: &DeviceId, channels: u16, direction: Direction) -> Result<Self> {
        let id = HSTRING::from(id.id());
        let client: IAudioClient = unsafe {
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            devices.GetDevice(&id)?.Activate(CLSCTX_ALL, None)?
        };
        let period = {
            let format = unsafe { client.GetMixFormat()? };
            let result = initialize(&client, format, channels);
            unsafe { CoTaskMemFree(Some(format.cast())) };
            result?
        };
        let ready = event(false)?;
        let (service, frames) = unsafe {
            client.SetEventHandle(handle(&ready))?;
            let service = match direction {
                Direction::Capture => Service::Capture(client.GetService()?),
                Direction::Playback => Service::Playback(client.GetService()?),
            };
            let frames = client.GetBufferSize()?;
            client.Start()?;
            (service, frames)
        };
        Ok(Self {
            client,
            service,
            ready,
            period,
            frames,
            channels: usize::from(channels),
        })
    }

    fn run(&self, callback: Callback, stop: &OwnedHandle) -> Result<()> {
        let _priority = AudioPriority::new();
        let events = [handle(stop), handle(&self.ready)];
        match (&self.service, callback) {
            (Service::Capture(client), Callback::Capture(mut capture)) => {
                let clock: Option<IAudioClock> = unsafe { self.client.GetService().ok() };
                let silence = vec![0.0; self.frames as usize * self.channels];
                while wait(&events)? {
                    while unsafe { client.GetNextPacketSize()? } != 0 {
                        let (mut data, mut frames, mut flags) = (ptr::null_mut(), 0, 0);
                        let mut first = 0;
                        unsafe {
                            client.GetBuffer(
                                &mut data,
                                &mut frames,
                                &mut flags,
                                None,
                                Some(&mut first),
                            )?
                        };
                        // GetBuffer and IAudioClock both report QPC time in 100 ns units.
                        let age = clock.as_ref().and_then(|clock| {
                            if first == 0
                                || flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR.0 as u32 != 0
                            {
                                return None;
                            }
                            let (mut pos, mut now) = (0, 0);
                            unsafe { clock.GetPosition(&mut pos, Some(&mut now)) }.ok()?;
                            Some(Duration::from_nanos(
                                now.checked_sub(first)?.checked_mul(100)?,
                            ))
                        });
                        let len = frames as usize * self.channels;
                        if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                            // A packet fits within the endpoint buffer.
                            if let Some(packet) = silence.get(..len) {
                                capture(packet, age);
                            } else {
                                unsafe { client.ReleaseBuffer(frames)? };
                                anyhow::bail!("Capture packet exceeded the endpoint buffer");
                            }
                        } else {
                            // WASAPI owns this packet until ReleaseBuffer.
                            capture(
                                unsafe { slice::from_raw_parts(data.cast::<f32>(), len) },
                                age,
                            );
                        }
                        unsafe { client.ReleaseBuffer(frames)? };
                    }
                }
            }
            (Service::Playback(client), Callback::Playback(mut playback)) => {
                while wait(&events)? {
                    let frames = self
                        .frames
                        .saturating_sub(unsafe { self.client.GetCurrentPadding()? });
                    if frames != 0 {
                        // The initialized mix format is interleaved float32.
                        let len = frames as usize * self.channels;
                        unsafe {
                            let data = client.GetBuffer(frames)?.cast::<f32>();
                            ptr::write_bytes(data, 0, len);
                            playback(slice::from_raw_parts_mut(data, len));
                            client.ReleaseBuffer(frames, 0)?;
                        }
                    }
                }
            }
            _ => anyhow::bail!("Audio callback direction did not match the endpoint"),
        }
        Ok(())
    }
}

impl Drop for EndpointStream {
    fn drop(&mut self) {
        let _ = unsafe { self.client.Stop() };
    }
}

fn initialize(client: &IAudioClient, format: *const WAVEFORMATEX, channels: u16) -> Result<u32> {
    const FLOAT_FORMAT: u16 = 3;
    const EXTENSIBLE_FORMAT: u16 = 0xfffe;
    const FLOAT_SUBFORMAT: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

    ensure!(!format.is_null(), "Missing endpoint mix format");
    let mix = unsafe { format.read_unaligned() };
    let float_format = mix.wFormatTag == FLOAT_FORMAT
        || mix.wFormatTag == EXTENSIBLE_FORMAT && mix.cbSize >= 22 && {
            let subformat =
                unsafe { format.cast::<WAVEFORMATEXTENSIBLE>().read_unaligned() }.SubFormat;
            subformat == FLOAT_SUBFORMAT
        };
    ensure!(
        float_format
            && mix.nChannels == channels
            && mix.nSamplesPerSec as usize == RATE
            && mix.wBitsPerSample == 32
            && u32::from(mix.nBlockAlign) == u32::from(channels) * 4,
        "Endpoint mix format does not support native 48 kHz float audio"
    );
    if let Ok(shared) = client.cast::<IAudioClient3>() {
        let (mut default, mut fundamental, mut minimum, mut maximum) = (0, 0, 0, 0);
        let short = unsafe {
            shared
                .GetSharedModeEnginePeriod(
                    format,
                    &mut default,
                    &mut fundamental,
                    &mut minimum,
                    &mut maximum,
                )
                .is_ok()
                && minimum > 0
                && minimum < default
                && shared
                    .InitializeSharedAudioStream(
                        AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                        minimum,
                        format,
                        None,
                    )
                    .is_ok()
        };
        if short {
            return Ok(minimum);
        }
    }

    let mut device_period = 0;
    unsafe {
        client.GetDevicePeriod(Some(&mut device_period), None)?;
        client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            200_000, // 20 ms in units of 100 ns.
            0,
            format,
            None,
        )?;
    }
    let frames = (device_period.max(1) as u64 * RATE as u64).div_ceil(10_000_000);
    Ok(frames.clamp(1, RATE as u64 / 5) as u32)
}

fn event(manual_reset: bool) -> Result<OwnedHandle> {
    // The returned handle is owned by this caller.
    unsafe {
        let event = CreateEventW(None, manual_reset, false, PCWSTR::null())?;
        Ok(OwnedHandle::from_raw_handle(event.0))
    }
}

fn handle(owned: &OwnedHandle) -> HANDLE {
    HANDLE(owned.as_raw_handle())
}

fn wait(events: &[HANDLE; 2]) -> Result<bool> {
    let event = unsafe { WaitForMultipleObjects(events, false, INFINITE) };
    if event == WAIT_OBJECT_0 {
        Ok(false)
    } else if event.0 == WAIT_OBJECT_0.0 + 1 {
        Ok(true)
    } else {
        Err(windows::core::Error::from_thread()).context("Wait for WASAPI audio")
    }
}

pub(in crate::audio) struct AudioPriority(Option<HANDLE>);

impl AudioPriority {
    pub fn new() -> Self {
        let mut task = 0;
        Self(unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task) }.ok())
    }
}

impl Drop for AudioPriority {
    fn drop(&mut self) {
        if let Some(handle) = self.0 {
            let _ = unsafe { AvRevertMmThreadCharacteristics(handle) };
        }
    }
}
