mod denoiser;
#[cfg(any(target_os = "windows", test))]
mod listener_pair;
#[cfg(native_pipewire)]
mod pipewire;
mod playback_queue;
mod stamp;
#[cfg(target_os = "linux")]
mod virtual_mic;
#[cfg(target_os = "windows")]
mod wasapi;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, Ordering::Relaxed},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, ensure};
use cpal::{
    Device, DeviceId, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use rtrb::{Consumer, Producer, RingBuffer};
use serde::{Deserialize, Serialize};

use denoiser::DenoiserPreparation;
#[cfg(native_pipewire)]
use playback_queue::GraphLead;
use playback_queue::{LateAudio, PlaybackQueue};

use crate::{
    dsp::{DELAY_SAMPLES, FLOOR_DB, Frame, HOP, Levels, Params, Pipeline, RATE, db_from_power},
    resample::{Converter, Drift},
};

#[cfg(target_os = "linux")]
use virtual_mic::CaptureWatch;
#[cfg(target_os = "windows")]
use wasapi::{AudioPriority, CaptureWatch, Direction, LowLatencyStream};

/// Provide the Pulse client with a correctly sized local authentication field.
/// A private Unix socket can use peer credentials even on a fresh install
/// where the audio server has never written a cookie file.
#[cfg(target_os = "linux")]
pub fn prepare_pulse_client() -> Result<()> {
    use std::{
        env,
        fs::OpenOptions,
        io::Write,
        os::unix::{fs::OpenOptionsExt, process::CommandExt},
        path::PathBuf,
        process::Command,
    };

    if pulseaudio::socket_path_from_env().is_none() || pulseaudio::cookie_path_from_env().is_some()
    {
        return Ok(());
    }

    let config_cookie = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .map(|config| config.join("pulse/cookie"))
        .filter(|file| file.is_file());
    let cookie = if let Some(file) = config_cookie {
        file
    } else {
        let runtime = env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .context("Audio server connection needs a local XDG runtime directory")?;
        let file = runtime.join("noisetrim-pulse-placeholder");
        let mut placeholder = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(&file)?;
        placeholder.lock()?;
        let size = placeholder.metadata()?.len();
        if size == 0 {
            placeholder.write_all(&[0; 256])?;
        } else {
            ensure!(size == 256, "Invalid local Pulse client placeholder");
        }
        file
    };

    // Apply the environment to a fresh process before any CPAL or GUI threads
    // exist. The executable re-enters this function with its cookie available.
    Err(Command::new(env::current_exe()?)
        .args(env::args_os().skip(1))
        .env("PULSE_COOKIE", cookie)
        .exec()
        .into())
}

#[derive(Debug, Clone)]
pub struct Endpoint {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    VirtualMic,
    Hardware(String),
}

#[cfg(target_os = "linux")]
const BUILT_IN_MIC_LABEL: Option<&str> = Some(virtual_mic::LABEL);
#[cfg(not(target_os = "linux"))]
const BUILT_IN_MIC_LABEL: Option<&str> = None;

impl Route {
    pub fn default_route() -> Option<Self> {
        BUILT_IN_MIC_LABEL.map(|_| Self::VirtualMic)
    }

    pub fn label(&self, outputs: &[Endpoint]) -> String {
        match self {
            Self::VirtualMic => BUILT_IN_MIC_LABEL
                .unwrap_or("Unavailable virtual microphone")
                .to_owned(),
            Self::Hardware(id) => outputs.iter().find(|point| point.id == *id).map_or_else(
                || "Unavailable output".to_owned(),
                |point| point.name.clone(),
            ),
        }
    }
}

#[derive(Default)]
pub struct Devices {
    pub inputs: Vec<Endpoint>,
    pub outputs: Vec<Endpoint>,
    pub listeners: Vec<Endpoint>,
    pub echo_speakers: Vec<Endpoint>,
    pub default_input: Option<String>,
}

impl Devices {
    pub fn query() -> Self {
        let host = cpal::default_host();
        let mut inputs = Vec::new();
        let mut listeners = Vec::new();
        for device in host.input_devices().into_iter().flatten() {
            let Ok(id) = device.id() else { continue };
            let input = selectable(&id, true);
            let listener = selectable_listener(&id);
            if input || listener {
                let endpoint = Endpoint {
                    id: id.to_string(),
                    name: device.to_string(),
                };
                if listener {
                    listeners.push(endpoint.clone());
                }
                if input {
                    inputs.push(endpoint);
                }
            }
        }
        let mut outputs = Vec::new();
        let mut echo_speakers = Vec::new();
        for device in host.output_devices().into_iter().flatten() {
            let Ok(id) = device.id() else { continue };
            if selectable(&id, false) {
                let endpoint = Endpoint {
                    id: id.to_string(),
                    name: device.to_string(),
                };
                if echo_reference::supports(&id) {
                    echo_speakers.push(endpoint.clone());
                }
                outputs.push(endpoint);
            }
        }
        let default_input = host
            .default_input_device()
            .and_then(|device| {
                let id = device.id().ok()?;
                selectable(&id, true).then_some(id)
            })
            .map(|id| id.to_string())
            .filter(|id| inputs.iter().any(|endpoint| endpoint.id == *id))
            .or_else(|| inputs.first().map(|endpoint| endpoint.id.clone()));
        Self {
            inputs,
            outputs,
            listeners,
            echo_speakers,
            default_input,
        }
    }
}

#[cfg(target_os = "windows")]
pub fn detect_listener(output: &str, input: Option<&str>) -> Option<String> {
    wasapi::detect_listener(output, input).ok().flatten()
}

fn selectable_listener(id: &DeviceId) -> bool {
    let _ = id;
    #[cfg(target_os = "linux")]
    {
        id.host() == cpal::HostId::PulseAudio
            && !matches!(id.id(), virtual_mic::SOURCE | virtual_mic::SINK_MONITOR)
    }
    #[cfg(target_os = "windows")]
    {
        id.host() == cpal::HostId::Wasapi
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

fn selectable(id: &DeviceId, input: bool) -> bool {
    #[cfg(target_os = "linux")]
    if id.host() == cpal::HostId::PulseAudio {
        return !matches!(id.id(), virtual_mic::SOURCE | virtual_mic::SINK)
            && !(input && id.id().ends_with(".monitor"));
    } else if id.host() == cpal::HostId::Alsa {
        return id.id() != "null";
    }
    let _ = (id, input);
    true
}

fn device(id: &str, input: bool) -> Result<Device> {
    let id: DeviceId = id.parse()?;
    let device = find_device(&id)?;
    ensure!(
        selectable(&id, input),
        "Choose a physical microphone or a selectable output"
    );
    Ok(device)
}

fn find_device(id: &DeviceId) -> Result<Device> {
    let host = cpal::host_from_id(id.host())?;
    host.device_by_id(id)
        .ok_or_else(|| cpal::Error::from(ErrorKind::DeviceNotAvailable))
        .with_context(|| format!("Audio device is unavailable ({id})"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum State {
    Starting,
    Reconnecting,
    WaitingForListener,
    Running,
    Stopping,
    Failed,
}

// A waiting status can be stale by the time the UI sees it. Ask the owner of
// the route to check again before a restart. No audio callback participates.
#[derive(Default)]
struct IdleCheck(AtomicU8);

impl IdleCheck {
    const CLEAR: u8 = 0;
    const REQUESTED: u8 = 1;
    const CONFIRMED: u8 = 2;
    const HELD: u8 = 3;

    fn change(&self, from: u8, to: u8) -> bool {
        self.0.compare_exchange(from, to, Relaxed, Relaxed).is_ok()
    }

    fn requested(&self) -> bool {
        self.0.load(Relaxed) == Self::REQUESTED
    }

    // Revoke the last confirmation before querying or opening a device.
    // If the UI has already claimed it, the route must stay closed.
    fn begin_poll(&self) -> bool {
        self.change(Self::CONFIRMED, Self::REQUESTED);
        self.0.load(Relaxed) != Self::HELD
    }
}

struct Controls {
    idle: IdleCheck,
    flags: AtomicU32,
    cutoff: AtomicU32,
    attenuation: AtomicI32,
    output_gain_db: AtomicI32,
}

impl Controls {
    fn new(params: Params) -> Self {
        let controls = Self {
            idle: IdleCheck::default(),
            flags: AtomicU32::new(0),
            cutoff: AtomicU32::new(0),
            attenuation: AtomicI32::new(0),
            output_gain_db: AtomicI32::new(0),
        };
        controls.store(params);
        controls
    }

    fn store(&self, params: Params) {
        self.flags.store(
            u32::from(params.high_pass)
                | (u32::from(params.denoise) << 1)
                | (u32::from(params.echo_cancel) << 2),
            Relaxed,
        );
        self.cutoff.store(params.cutoff.to_bits(), Relaxed);
        self.attenuation.store(params.attenuation, Relaxed);
        self.output_gain_db.store(params.output_gain_db, Relaxed);
    }

    fn load(&self) -> Params {
        let flags = self.flags.load(Relaxed);
        Params {
            high_pass: flags & 1 != 0,
            denoise: flags & 2 != 0,
            echo_cancel: flags & 4 != 0,
            cutoff: f32::from_bits(self.cutoff.load(Relaxed)),
            attenuation: self.attenuation.load(Relaxed),
            output_gain_db: self.output_gain_db.load(Relaxed),
        }
    }
}

/// Playback capture status. A silent or idle device can be open before
/// the first loopback packet arrives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum EchoStatus {
    Unavailable,
    Waiting,
    Receiving,
}

struct Meters {
    enabled: AtomicBool,
    output: AtomicU32,
    echo_status: AtomicU32,
    echo_delay: AtomicU32,
    underruns: AtomicU32,
    input_dropped: AtomicU32,
    output_dropped: AtomicU32,
    playback_target: AtomicU32,
    capture_quantum: AtomicU32,
    playback_frames: AtomicU32,
    capture_frames: AtomicU32,
}

impl Meters {
    fn new() -> Self {
        Self {
            enabled: AtomicBool::new(true),
            output: AtomicU32::new(FLOOR_DB.to_bits()),
            echo_status: AtomicU32::new(EchoStatus::Unavailable as u32),
            echo_delay: AtomicU32::new(0),
            underruns: AtomicU32::new(0),
            input_dropped: AtomicU32::new(0),
            output_dropped: AtomicU32::new(0),
            playback_target: AtomicU32::new(0),
            capture_quantum: AtomicU32::new(0),
            playback_frames: AtomicU32::new(0),
            capture_frames: AtomicU32::new(0),
        }
    }

    fn clear_levels(&self) {
        self.output.store(FLOOR_DB.to_bits(), Relaxed);
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Dropouts {
    pub underruns: u32,
    pub input_samples: u32,
    pub output_samples: u32,
}

pub struct Session {
    worker: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    controls: Arc<Controls>,
    meters: Arc<Meters>,
    messages: Receiver<Message>,
    pub levels: Consumer<Levels>,
    pub state: State,
    pub error: Option<String>,
}

#[derive(Clone, Default, PartialEq, Eq)]
pub enum Listener {
    #[default]
    Continuous,
    Device(String),
}

impl Session {
    pub fn start(
        input: String,
        route: Route,
        params: Params,
        wake_ui: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        Self::start_with_listener(input, route, Listener::default(), params, wake_ui)
    }

    pub fn start_with_listener(
        input: String,
        route: Route,
        listener: Listener,
        params: Params,
        wake_ui: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        Self::start_with_speaker(input, route, listener, None, params, wake_ui)
    }

    pub fn start_with_speaker(
        input: String,
        route: Route,
        listener: Listener,
        speaker: Option<String>,
        params: Params,
        wake_ui: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        Self::start_routed(input, Some(route), listener, speaker, params, wake_ui)
    }

    pub fn start_listening(
        input: String,
        params: Params,
        wake_ui: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        Self::start_routed(input, None, Listener::Continuous, None, params, wake_ui)
    }

    pub fn start_routed(
        input: String,
        route: Option<Route>,
        listener: Listener,
        speaker: Option<String>,
        params: Params,
        wake_ui: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        if let Listener::Device(listener) = &listener {
            ensure!(
                *listener != input,
                "Choose a listener device different from the microphone"
            );
            ensure!(
                matches!(route, Some(Route::Hardware(_))),
                "Choose a playback device for this listener"
            );
        }
        let stop = Arc::new(AtomicBool::new(false));
        let controls = Arc::new(Controls::new(params));
        let meters = Arc::new(Meters::new());
        let (notify, messages) = mpsc::channel();
        let (telemetry, levels) = RingBuffer::new(120);
        let worker = Worker {
            stop: stop.clone(),
            controls: controls.clone(),
            meters: meters.clone(),
            speaker,
            notify,
            telemetry,
            wake_ui: Box::new(wake_ui),
            state: State::Starting,
        };
        let worker = thread::Builder::new()
            .name("noisetrim-audio".into())
            .spawn(move || {
                let mut worker = worker;
                if let Err(error) = worker.run(&input, route, &listener) {
                    worker.report(Message::Failure(format!("{error:#}")));
                } else {
                    (worker.wake_ui)();
                }
            })
            .context("Start audio worker")?;
        Ok(Self {
            worker: Some(worker),
            stop,
            controls,
            meters,
            messages,
            levels,
            state: State::Starting,
            error: None,
        })
    }

    pub fn update(&mut self, params: Params) {
        self.controls.store(params);
        if self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.is_finished())
            && let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            self.state = State::Failed;
            self.error = Some("The audio worker stopped unexpectedly".into());
        }
        for message in self.messages.try_iter() {
            match message {
                Message::State(state) if !self.stop.load(Relaxed) => self.state = state,
                Message::State(_) => {}
                Message::Failure(error) if !self.stop.load(Relaxed) => {
                    self.state = State::Failed;
                    self.error = Some(error);
                }
                Message::Failure(_) => {}
            }
        }
    }

    pub fn is_finished(&self) -> bool {
        self.worker.is_none()
    }

    /// Ask for a fresh listener check without blocking the UI. A successful
    /// claim lasts until the session stops or the caller releases it.
    pub fn hold_if_idle(&self) -> bool {
        if self.state != State::WaitingForListener {
            return false;
        }
        let idle = &self.controls.idle;
        if idle.change(IdleCheck::CONFIRMED, IdleCheck::HELD) {
            return true;
        }
        if idle.change(IdleCheck::CLEAR, IdleCheck::REQUESTED)
            && let Some(worker) = &self.worker
        {
            worker.thread().unpark();
        }
        false
    }

    pub fn release_idle(&self) {
        if self.controls.idle.0.swap(IdleCheck::CLEAR, Relaxed) == IdleCheck::HELD
            && let Some(worker) = &self.worker
        {
            worker.thread().unpark();
        }
    }

    pub fn output_db(&self) -> f32 {
        f32::from_bits(self.meters.output.load(Relaxed))
    }

    pub fn set_metering(&self, enabled: bool) {
        if self.meters.enabled.swap(enabled, Relaxed) && !enabled {
            self.meters.clear_levels();
        }
    }

    pub fn echo_reference_ready(&self) -> bool {
        self.echo_status() == EchoStatus::Receiving
    }

    /// Additional AEC buffering in 48 kHz samples at the last processed
    /// block. Device buffers and the denoiser's own delay are excluded.
    pub fn echo_delay_samples(&self) -> u32 {
        self.meters.echo_delay.load(Relaxed)
    }

    pub fn echo_status(&self) -> EchoStatus {
        match self.meters.echo_status.load(Relaxed) {
            v if v == EchoStatus::Receiving as u32 => EchoStatus::Receiving,
            v if v == EchoStatus::Waiting as u32 => EchoStatus::Waiting,
            _ => EchoStatus::Unavailable,
        }
    }

    pub fn dropouts(&self) -> Dropouts {
        Dropouts {
            underruns: self.meters.underruns.load(Relaxed),
            input_samples: self.meters.input_dropped.load(Relaxed),
            output_samples: self.meters.output_dropped.load(Relaxed),
        }
    }

    pub fn stop(&mut self) {
        self.state = State::Stopping;
        self.stop.store(true, Relaxed);
        if let Some(worker) = &self.worker {
            worker.thread().unpark();
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

enum Message {
    State(State),
    Failure(String),
}

struct Worker {
    stop: Arc<AtomicBool>,
    controls: Arc<Controls>,
    meters: Arc<Meters>,
    speaker: Option<String>,
    notify: mpsc::Sender<Message>,
    telemetry: Producer<Levels>,
    wake_ui: Box<dyn Fn() + Send>,
    state: State,
}

const FIRST_RETRY: Duration = Duration::from_millis(250);
const MAX_RETRY: Duration = Duration::from_secs(4);

struct ListenerSignal {
    pending: AtomicBool,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    worker: thread::Thread,
}

impl ListenerSignal {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: AtomicBool::new(false),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            worker: thread::current(),
        })
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn notify(&self) {
        self.pending.store(true, Relaxed);
        self.worker.unpark();
    }

    fn take(&self) -> bool {
        self.pending.swap(false, Relaxed)
    }
}

impl Worker {
    fn report(&self, message: Message) {
        let _ = self.notify.send(message);
        (self.wake_ui)();
    }

    fn set_state(&mut self, state: State) {
        if self.state != state {
            if state != State::Running {
                self.meters.echo_delay.store(0, Relaxed);
                self.meters
                    .echo_status
                    .store(EchoStatus::Unavailable as u32, Relaxed);
            }
            self.state = state;
            self.report(Message::State(state));
        }
    }

    fn wait_to_reconnect(&mut self, error: anyhow::Error, delay: &mut Duration) -> Result<()> {
        if !can_reconnect(&error) {
            return Err(error);
        }
        self.meters.clear_levels();
        self.set_state(State::Reconnecting);
        let retry_at = Instant::now() + *delay;
        // A callback from a closing stream may have left an unpark token.
        while !self.stop.load(Relaxed)
            && let Some(remaining) = retry_at.checked_duration_since(Instant::now())
        {
            thread::park_timeout(remaining);
        }
        *delay = (*delay * 2).min(MAX_RETRY);
        Ok(())
    }

    fn run(&mut self, input: &str, route: Option<Route>, listener: &Listener) -> Result<()> {
        let mut denoiser = DenoiserPreparation::new(self.controls.load())?;
        let listener_signal = ListenerSignal::new();
        let mut retry_delay = FIRST_RETRY;
        while !self.stop.load(Relaxed) {
            let result = Routing::open(input, route.as_ref(), listener, &listener_signal).and_then(
                |mut routing| {
                    self.run_route(
                        input,
                        &mut routing,
                        &mut denoiser,
                        &listener_signal,
                        &mut retry_delay,
                    )
                },
            );
            if let Err(error) = result {
                self.wait_to_reconnect(error, &mut retry_delay)?;
            }
        }
        Ok(())
    }

    fn run_route(
        &mut self,
        input: &str,
        routing: &mut Routing,
        denoiser: &mut DenoiserPreparation,
        listener_signal: &ListenerSignal,
        retry_delay: &mut Duration,
    ) -> Result<()> {
        let mut active = None;
        #[cfg(target_os = "windows")]
        let mut priority = None;
        let mut check_at = Instant::now();

        while !self.stop.load(Relaxed) {
            #[cfg(target_os = "windows")]
            if active.is_none() {
                priority = None;
            }
            let params = self.controls.load();
            let now = Instant::now();
            if listener_signal.take()
                || now >= check_at
                || (active.is_none() && self.controls.idle.requested())
            {
                if active.is_none() && !self.controls.idle.begin_poll() {
                    check_at = now;
                    thread::park();
                    continue;
                }
                // A request made during the device query needs a new query.
                let verify_idle = self.controls.idle.requested();
                let (demand, interval) = routing.demand()?;
                let next_state = if demand {
                    if active.is_none() {
                        routing.check_endpoint()?;
                        match self.open_streams(input, routing, params, denoiser) {
                            Ok(streams) => {
                                active = Some(streams);
                                #[cfg(target_os = "windows")]
                                priority.get_or_insert_with(AudioPriority::new);
                            }
                            Err(error) => {
                                self.wait_to_reconnect(error, retry_delay)?;
                                check_at = Instant::now();
                                continue;
                            }
                        }
                    }
                    State::Running
                } else {
                    if active.take().is_some() {
                        self.meters.clear_levels();
                    }
                    *retry_delay = FIRST_RETRY;
                    State::WaitingForListener
                };
                self.set_state(next_state);
                if verify_idle
                    && !demand
                    && self
                        .controls
                        .idle
                        .change(IdleCheck::REQUESTED, IdleCheck::CONFIRMED)
                {
                    (self.wake_ui)();
                }
                check_at = now + interval;
            }

            if let Some(streams) = &mut active {
                if let Some(model) = denoiser.update(params)? {
                    streams.capture.pipeline.set_denoiser(model);
                }
                let processed = streams.check(&self.meters, now).and_then(|()| {
                    streams.echo.update(
                        params.echo_cancel && !matches!(routing, Routing::DefaultOutput),
                        self.speaker.as_deref(),
                        routing.output_id(),
                        now,
                    );
                    let result = streams.capture.tick(
                        params,
                        &self.meters,
                        &mut self.telemetry,
                        &mut streams.echo,
                        |audio| streams.output.write(audio),
                    );
                    self.meters
                        .echo_status
                        .store(streams.echo.status() as u32, Relaxed);
                    result
                });
                match processed {
                    Ok(true) => {
                        *retry_delay = FIRST_RETRY;
                        continue;
                    }
                    Ok(false) => {}
                    Err(error) => {
                        active = None;
                        self.wait_to_reconnect(error, retry_delay)?;
                        check_at = Instant::now();
                        continue;
                    }
                }
            }

            let until_check = check_at.saturating_duration_since(Instant::now());
            thread::park_timeout(if active.is_some() {
                until_check.min(Duration::from_millis(20))
            } else {
                until_check
            });
        }
        Ok(())
    }

    fn open_streams(
        &self,
        input: &str,
        routing: &Routing,
        params: Params,
        denoiser: &DenoiserPreparation,
    ) -> Result<Streams> {
        let input = device(input, true).context("Find the selected microphone")?;
        let pipeline = Pipeline::with_denoiser(params, denoiser.for_capture());
        let echo = echo_reference::EchoReference::default();
        #[cfg(native_pipewire)]
        if let Routing::Native(source) = routing {
            let output = Output::open_native(source, self.meters.clone());
            let capture = Active::new_native(source, &input.id()?, pipeline, self.meters.clone())?;
            return Ok(Streams {
                capture,
                output,
                echo,
                capture_activity: StreamActivity::new(self.meters.capture_frames.load(Relaxed)),
                playback_activity: StreamActivity::new(self.meters.playback_frames.load(Relaxed)),
                pulse: None,
            });
        }
        let destination = routing.destination()?;
        #[cfg(target_os = "linux")]
        let pulse = virtual_mic::StreamDevices::new(&input.id()?, &destination.id()?)?;
        let output = Output::open(destination, self.meters.clone())?;
        let capture = Active::new(input, pipeline, self.meters.clone())?;
        Ok(Streams {
            capture,
            output,
            echo,
            capture_activity: StreamActivity::new(self.meters.capture_frames.load(Relaxed)),
            playback_activity: StreamActivity::new(self.meters.playback_frames.load(Relaxed)),
            #[cfg(target_os = "linux")]
            pulse,
        })
    }
}

fn can_reconnect(error: &anyhow::Error) -> bool {
    if let Some(error) = error.downcast_ref::<cpal::Error>() {
        return matches!(
            error.kind(),
            ErrorKind::DeviceNotAvailable
                | ErrorKind::DeviceBusy
                | ErrorKind::HostUnavailable
                | ErrorKind::StreamInvalidated
        );
    }
    #[cfg(target_os = "linux")]
    {
        virtual_mic::can_reconnect(error)
    }
    #[cfg(target_os = "windows")]
    {
        wasapi::can_reconnect(error)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    false
}

struct Streams {
    capture: Active,
    output: Output,
    echo: echo_reference::EchoReference,
    capture_activity: StreamActivity,
    playback_activity: StreamActivity,
    #[cfg(target_os = "linux")]
    pulse: Option<virtual_mic::StreamDevices>,
}

impl Streams {
    fn check(&mut self, meters: &Meters, now: Instant) -> Result<()> {
        self.output.check()?;
        #[cfg(target_os = "linux")]
        if let Some(devices) = &mut self.pulse {
            devices.check(now)?;
        }
        #[cfg(native_pipewire)]
        if let AudioStream::PipeWireCapture { stream } = &self.capture._capture {
            stream.check()?;
        }
        self.capture_activity
            .check(meters.capture_frames.load(Relaxed), now)
            .context("Microphone stream stopped delivering audio")?;
        #[cfg(native_pipewire)]
        if let AudioStream::PipeWirePlayback { stream } = &self.output._stream
            && !stream.source.is_streaming()
        {
            self.playback_activity = StreamActivity::new(meters.playback_frames.load(Relaxed));
            return Ok(());
        }
        self.playback_activity
            .check(meters.playback_frames.load(Relaxed), now)
            .context("Output stream stopped requesting audio")
    }
}

struct StreamActivity {
    frames: u32,
    last_progress: Instant,
}

impl StreamActivity {
    fn new(frames: u32) -> Self {
        Self {
            frames,
            last_progress: Instant::now(),
        }
    }

    fn check(&mut self, frames: u32, now: Instant) -> Result<()> {
        if frames != self.frames {
            self.frames = frames;
            self.last_progress = now;
        } else if now.saturating_duration_since(self.last_progress) >= Duration::from_secs(3) {
            // Some drivers stop calling back after suspend without reporting an error.
            return Err(cpal::Error::from(ErrorKind::StreamInvalidated).into());
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn loss_of_callbacks_requires_reconnecting() -> Result<()> {
    let mut activity = StreamActivity::new(0);
    let start = activity.last_progress;
    activity.check(480, start + Duration::from_secs(2))?;
    activity.check(480, start + Duration::from_secs(4))?;
    let error = activity
        .check(480, start + Duration::from_secs(5))
        .unwrap_err();
    assert!(can_reconnect(&error));
    Ok(())
}

enum Routing {
    #[cfg(native_pipewire)]
    Native(std::rc::Rc<pipewire::Source>),
    Hardware(String),
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    WatchedOutput(String, CaptureWatch),
    #[cfg(target_os = "linux")]
    Virtual(virtual_mic::VirtualMic),
    DefaultOutput,
}

impl Routing {
    fn open(
        input: &str,
        route: Option<&Route>,
        listener: &Listener,
        signal: &Arc<ListenerSignal>,
    ) -> Result<Self> {
        let _ = (input, listener, signal);
        match route {
            Some(Route::Hardware(id)) => {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                if let Listener::Device(listener) = listener {
                    let watch = CaptureWatch::for_input(listener, signal)
                        .context("Open listener device")?;
                    return Ok(Self::WatchedOutput(id.clone(), watch));
                }
                Ok(Self::Hardware(id.clone()))
            }
            #[cfg(target_os = "linux")]
            Some(Route::VirtualMic) => {
                #[cfg(native_pipewire)]
                match pipewire::Source::try_open(input, Arc::clone(signal)) {
                    Ok(Some(source)) => return Ok(Self::Native(source)),
                    Ok(None) => {}
                    Err(error) => eprintln!("Use PulseAudio for the virtual microphone: {error:#}"),
                }
                let mut endpoint = virtual_mic::VirtualMic::new()?;
                endpoint.watch_listener(signal);
                Ok(Self::Virtual(endpoint))
            }
            #[cfg(not(target_os = "linux"))]
            Some(Route::VirtualMic) => anyhow::bail!("Choose a playback device for your output"),
            None => Ok(Self::DefaultOutput),
        }
    }

    fn demand(&mut self) -> Result<(bool, Duration)> {
        Ok(match self {
            #[cfg(native_pipewire)]
            Self::Native(source) => {
                source.check()?;
                (source.is_streaming(), Duration::from_secs(1))
            }
            Self::Hardware(_) | Self::DefaultOutput => (true, Duration::from_secs(60)),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::WatchedOutput(_, watch) => (
                watch.is_listened_to().context("Check listener device")?,
                watch.poll_interval(),
            ),
            #[cfg(target_os = "linux")]
            Self::Virtual(endpoint) => (
                endpoint
                    .is_listened_to()
                    .context("Check who is recording the virtual mic")?,
                endpoint.poll_interval(),
            ),
        })
    }

    fn output_id(&self) -> Option<&str> {
        match self {
            Self::Hardware(id) => Some(id),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::WatchedOutput(id, _) => Some(id),
            _ => None,
        }
    }

    fn destination(&self) -> Result<Device> {
        match self {
            #[cfg(native_pipewire)]
            Self::Native(_) => unreachable!("PipeWire routes open their own streams"),
            Self::Hardware(id) => device(id, false),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::WatchedOutput(id, _) => device(id, false),
            #[cfg(target_os = "linux")]
            Self::Virtual(endpoint) => find_device(&endpoint.sink_id()),
            Self::DefaultOutput => {
                let output = cpal::default_host()
                    .default_output_device()
                    .ok_or_else(|| cpal::Error::from(ErrorKind::DeviceNotAvailable))
                    .context("No default playback device")?;
                let id = output.id()?;
                ensure!(selectable(&id, false), "Choose a system playback device");
                Ok(output)
            }
        }
    }

    fn check_endpoint(&mut self) -> Result<()> {
        #[cfg(target_os = "linux")]
        if let Self::Virtual(endpoint) = self {
            endpoint.check()?;
        }
        Ok(())
    }
}

enum AudioStream {
    #[cfg(native_pipewire)]
    PipeWireCapture {
        stream: pipewire::Capture,
    },
    #[cfg(native_pipewire)]
    PipeWirePlayback {
        stream: pipewire::Playback,
    },
    Cpal {
        _stream: Stream,
    },
    #[cfg(target_os = "windows")]
    LowLatency {
        _stream: LowLatencyStream,
    },
}

struct Output {
    _stream: AudioStream,
    queue: Producer<f32>,
    converter: Option<Converter>,
    rate: usize,
    drift: Drift,
    meters: Arc<Meters>,
    errors: Receiver<anyhow::Error>,
}

impl Output {
    fn open(device: Device, meters: Arc<Meters>) -> Result<Self> {
        let (error_tx, errors) = mpsc::sync_channel(2);
        let config = device
            .default_output_config()
            .context("Read output format")?;
        let rate = config.sample_rate() as usize;
        ensure!(rate >= 8_000, "Unsupported audio sample rate");
        let (queue, receiver) = RingBuffer::new(rate / 4);
        let stream = open_playback(
            &device,
            stream_config(&device, &config),
            config.sample_format(),
            receiver,
            meters.clone(),
            error_tx,
        )
        .context("Open output")?;
        Ok(Self {
            _stream: stream,
            queue,
            converter: Some(Converter::new(RATE, rate, HOP)?),
            rate,
            drift: Drift::new(),
            meters,
            errors,
        })
    }

    #[cfg(native_pipewire)]
    fn open_native(source: &std::rc::Rc<pipewire::Source>, meters: Arc<Meters>) -> Self {
        let (queue, receiver) = RingBuffer::new(RATE / 4);
        let (_error_tx, errors) = mpsc::sync_channel(2);
        let stream = source.playback(pipewire_playback(receiver, meters.clone(), Instant::now));
        Self {
            _stream: AudioStream::PipeWirePlayback { stream },
            queue,
            converter: None,
            rate: RATE,
            drift: Drift::new(),
            meters,
            errors,
        }
    }

    fn check(&self) -> Result<()> {
        if let Ok(error) = self.errors.try_recv() {
            return Err(error);
        }
        Ok(())
    }

    fn write(&mut self, audio: &Frame) -> Result<()> {
        #[cfg(native_pipewire)]
        if let AudioStream::PipeWirePlayback { stream } = &self._stream
            && !stream.source.is_streaming()
        {
            return Ok(());
        }
        let audio = if let Some(converter) = &mut self.converter {
            let target = self.meters.playback_target.load(Relaxed) as usize;
            let queued = self.queue.buffer().capacity() - self.queue.slots();
            let trim = self.drift.trim(queued, target, self.rate);
            converter.trim(trim)?;
            converter.run(audio)?
        } else {
            audio.as_slice()
        };
        let dropped = self.queue.push_partial_slice(audio).1.len();
        self.meters
            .output_dropped
            .fetch_add(dropped as u32, Relaxed);
        Ok(())
    }
}

struct Active {
    _capture: AudioStream,
    input: Consumer<stamp::Sample>,
    errors: Receiver<anyhow::Error>,
    pipeline: Pipeline,
    input_converter: Option<Converter>,
    input_buffer: Vec<f32>,
    frame: Frame,
    fill: usize,
    frame_time: Option<Instant>,
    input_clock: stamp::CaptureClock,
    input_rate: usize,
    hop_count: usize,
}

impl Active {
    fn new(input: Device, pipeline: Pipeline, meters: Arc<Meters>) -> Result<Self> {
        let input_config = input
            .default_input_config()
            .context("Read microphone format")?;
        let input_rate = input_config.sample_rate() as usize;
        ensure!(input_rate >= 8_000, "Unsupported audio sample rate");
        let (capture_tx, capture_rx) = RingBuffer::new(input_rate / 4);
        let (error_tx, errors) = mpsc::sync_channel(2);
        let input_chunk = input_rate / 100;
        let input_converter = if input_rate == RATE {
            None
        } else {
            Some(Converter::new(input_rate, RATE, input_chunk)?)
        };
        meters.capture_quantum.store(0, Relaxed);

        let capture = open_capture(
            &input,
            stream_config(&input, &input_config),
            input_config.sample_format(),
            capture_tx,
            meters,
            error_tx,
        )
        .context("Open microphone")?;
        Ok(Self {
            _capture: capture,
            input: capture_rx,
            errors,
            pipeline,
            input_converter,
            input_buffer: vec![0.0; input_chunk],
            frame: [0.0; HOP],
            fill: 0,
            frame_time: None,
            input_clock: stamp::CaptureClock::default(),
            input_rate,
            hop_count: 0,
        })
    }

    #[cfg(native_pipewire)]
    fn new_native(
        source: &pipewire::Source,
        input: &DeviceId,
        pipeline: Pipeline,
        meters: Arc<Meters>,
    ) -> Result<Self> {
        let (capture_tx, capture_rx) = RingBuffer::new(RATE / 4);
        let (_error_tx, errors) = mpsc::sync_channel(2);
        meters.capture_quantum.store(0, Relaxed);
        let mut callback = capture_audio(capture_tx, meters, 1, RATE);
        let stream = source.capture(input, move |samples| callback(samples, None))?;
        Ok(Self {
            _capture: AudioStream::PipeWireCapture { stream },
            input: capture_rx,
            errors,
            pipeline,
            input_converter: None,
            input_buffer: vec![0.0; HOP],
            frame: [0.0; HOP],
            fill: 0,
            frame_time: None,
            input_clock: stamp::CaptureClock::default(),
            input_rate: RATE,
            hop_count: 0,
        })
    }

    fn reset_capture(
        &mut self,
        echo: &mut echo_reference::EchoReference,
        at: Instant,
    ) -> Result<()> {
        // Keep speech buffered across small gaps. After a jump longer than
        // DPDFNet's entire delay, even the newest buffered sample is stale.
        if self.input_clock.gap_seconds(at) >= DELAY_SAMPLES as f64 / RATE as f64 {
            self.pipeline.clear_history();
        }
        self.fill = 0;
        self.frame_time = None;
        self.input_clock = stamp::CaptureClock::default();
        if let Some(converter) = &mut self.input_converter {
            converter.reset();
        }
        echo.capture_discontinuity()
    }

    fn tick(
        &mut self,
        params: Params,
        meters: &Meters,
        telemetry: &mut Producer<Levels>,
        echo: &mut echo_reference::EchoReference,
        mut send: impl FnMut(&Frame) -> Result<()>,
    ) -> Result<bool> {
        if let Ok(error) = self.errors.try_recv() {
            return Err(error);
        }

        let backlog = self.input.slots();
        let quantum = meters.capture_quantum.load(Relaxed) as usize;
        let max_backlog = (self.input_rate * 60 / 1_000).max(quantum + 2 * self.input_buffer.len());
        if backlog > max_backlog {
            // Catch up to the current microphone audio after a long worker stall.
            let keep = quantum.max(self.input_buffer.len()) + self.input_buffer.len();
            let excess = backlog - keep;
            self.input.read_chunk(excess)?.commit_all();
            meters.input_dropped.fetch_add(excess as u32, Relaxed);
            let at = self.input.peek()?.time(self.input_rate);
            self.reset_capture(echo, at)?;
        }
        let count = self.input_buffer.len();
        if self.input.slots() < count {
            return Ok(false);
        }
        let discarded = stamp::discard_gap(&mut self.input, count, self.input_rate)?;
        if discarded > 0 {
            meters.input_dropped.fetch_add(discarded as u32, Relaxed);
            let at = self.input.peek()?.time(self.input_rate);
            self.reset_capture(echo, at)?;
            return Ok(true);
        }
        let at = stamp::read(&mut self.input, &mut self.input_buffer, self.input_rate)?;
        if self.input_clock.gap_seconds(at) > 0.002 {
            self.reset_capture(echo, at)?;
        }
        let mut samples = if let Some(converter) = &mut self.input_converter {
            converter.run(&self.input_buffer)?
        } else {
            self.input_buffer.as_slice()
        };

        let at = self
            .input_clock
            .convert(at, count, self.input_rate, samples.len());
        let mut offset = 0;
        while !samples.is_empty() {
            if self.fill == 0 {
                self.frame_time = Some(at + stamp::duration(offset, RATE));
            }
            let take = (HOP - self.fill).min(samples.len());
            self.frame[self.fill..self.fill + take].copy_from_slice(&samples[..take]);
            self.fill += take;
            offset += take;
            samples = &samples[take..];
            if self.fill == HOP {
                self.hop_count = (self.hop_count + 1) % 5;
                let measure = self.hop_count == 0 && meters.enabled.load(Relaxed);
                let (audio, levels) =
                    self.pipeline
                        .process_frame(&self.frame, params, measure, |filtered| {
                            echo.process_at(filtered, self.frame_time.expect("timestamped capture"))
                        })?;
                self.fill = 0;
                send(&audio)?;
                meters
                    .echo_delay
                    .store(self.pipeline.echo_delay_samples() as u32, Relaxed);
                if measure {
                    let _ = telemetry.push(levels);
                }
            }
        }
        Ok(true)
    }
}

fn stream_config(device: &Device, supported: &SupportedStreamConfig) -> StreamConfig {
    let config = supported.config();
    #[cfg(target_os = "linux")]
    if device
        .id()
        .is_ok_and(|id| id.host() == cpal::HostId::PulseAudio)
    {
        return StreamConfig {
            buffer_size: cpal::BufferSize::Fixed(config.sample_rate / 100),
            ..config
        };
    }
    let _ = device;
    config
}

macro_rules! pcm_format {
    ($format:expr, $function:ident, $($arg:expr),+ $(,)?) => {
        match $format {
            SampleFormat::F32 => $function::<f32>($($arg),+),
            SampleFormat::F64 => $function::<f64>($($arg),+),
            SampleFormat::I8 => $function::<i8>($($arg),+),
            SampleFormat::I16 => $function::<i16>($($arg),+),
            SampleFormat::I24 => $function::<cpal::I24>($($arg),+),
            SampleFormat::I32 => $function::<i32>($($arg),+),
            SampleFormat::I64 => $function::<i64>($($arg),+),
            SampleFormat::U8 => $function::<u8>($($arg),+),
            SampleFormat::U16 => $function::<u16>($($arg),+),
            SampleFormat::U24 => $function::<cpal::U24>($($arg),+),
            SampleFormat::U32 => $function::<u32>($($arg),+),
            SampleFormat::U64 => $function::<u64>($($arg),+),
            unsupported => Err(anyhow!("Unsupported PCM format {unsupported}")),
        }
    };
}

mod echo_reference;
#[cfg(test)]
pub(crate) use echo_reference::replay::scheduled_playback;

fn open_capture(
    device: &Device,
    config: StreamConfig,
    format: SampleFormat,
    output: Producer<stamp::Sample>,
    meters: Arc<Meters>,
    errors: SyncSender<anyhow::Error>,
) -> Result<AudioStream> {
    #[cfg(target_os = "windows")]
    if format == SampleFormat::F32
        && let Ok(id) = device.id()
        && let Some(stream) =
            LowLatencyStream::open(id, &config, Direction::Capture, errors.clone())
    {
        let callback = capture_audio(output, meters, config.channels as usize, RATE);
        return Ok(AudioStream::LowLatency {
            _stream: stream.capture(callback)?,
        });
    }
    pcm_format!(format, capture, device, config, output, meters, errors)
}

fn open_playback(
    device: &Device,
    config: StreamConfig,
    format: SampleFormat,
    input: Consumer<f32>,
    meters: Arc<Meters>,
    errors: SyncSender<anyhow::Error>,
) -> Result<AudioStream> {
    #[cfg(target_os = "windows")]
    if format == SampleFormat::F32
        && let Ok(id) = device.id()
        && let Some(stream) =
            LowLatencyStream::open(id, &config, Direction::Playback, errors.clone())
    {
        let callback = playback_audio(
            input,
            meters,
            config.channels as usize,
            config.sample_rate as usize,
            Some(stream.period()),
            true,
        );
        return Ok(AudioStream::LowLatency {
            _stream: stream.playback(callback)?,
        });
    }
    pcm_format!(format, playback, device, config, input, meters, errors)
}

fn report_error(
    error: cpal::Error,
    name: &'static str,
    meters: &Meters,
    errors: &SyncSender<anyhow::Error>,
) {
    match error.kind() {
        cpal::ErrorKind::Xrun => {
            meters.underruns.fetch_add(1, Relaxed);
        }
        ErrorKind::RealtimeDenied | ErrorKind::DeviceChanged => {}
        _ => {
            let _ = errors.try_send(anyhow::Error::new(error).context(name));
        }
    }
}

fn capture<T>(
    device: &Device,
    config: StreamConfig,
    output: Producer<stamp::Sample>,
    meters: Arc<Meters>,
    errors: SyncSender<anyhow::Error>,
) -> Result<AudioStream>
where
    T: SizedSample + 'static,
    f32: FromSample<T>,
{
    let mut callback = capture_audio(
        output,
        meters.clone(),
        config.channels as usize,
        config.sample_rate as usize,
    );
    let stream = device.build_input_stream(
        config,
        move |data: &[T], info| callback(data, stamp::age(info)),
        move |error| report_error(error, "Microphone", &meters, &errors),
        Some(Duration::from_secs(2)),
    )?;
    stream.play().context("Start microphone")?;
    Ok(AudioStream::Cpal { _stream: stream })
}

fn capture_audio<T>(
    mut output: Producer<stamp::Sample>,
    meters: Arc<Meters>,
    channels: usize,
    rate: usize,
) -> impl FnMut(&[T], Option<Duration>) + Send
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let worker = thread::current();
    let mut clock = stamp::PacketClock::default();
    move |data, age| {
        let frames = data.len() / channels;
        let start = clock.start(Instant::now(), age, stamp::duration(frames, rate));
        meters.capture_frames.fetch_add(frames as u32, Relaxed);
        let take = output.slots().min(frames);
        meters.capture_quantum.fetch_max(frames as u32, Relaxed);
        if let Ok(chunk) = output.write_chunk_uninit(take) {
            chunk.fill_from_iter(data.chunks_exact(channels).enumerate().map(|(i, frame)| {
                let sum: f64 = frame
                    .iter()
                    .map(|s| s.to_sample::<f32>())
                    .filter(|s| s.is_finite())
                    .map(f64::from)
                    .sum();
                stamp::Sample::new((sum / channels as f64).clamp(-1.0, 1.0) as f32, start, i)
            }));
            worker.unpark();
        }
        if frames > take {
            meters
                .input_dropped
                .fetch_add((frames - take) as u32, Relaxed);
        }
    }
}

/// Keep the virtual microphone on a stable timeline within the PipeWire graph.
/// Any sample that missed its deadline is replaced once and discarded when it arrives.
#[cfg(native_pipewire)]
fn pipewire_playback(
    mut ring: Consumer<f32>,
    meters: Arc<Meters>,
    clock: impl Fn() -> Instant + Send,
) -> impl FnMut(&mut [f32]) + Send {
    let mut primed = false;
    let mut late = LateAudio::default();
    let mut target = 2 * HOP;
    let mut input_dropped = meters.input_dropped.load(Relaxed);
    let mut playback_at = clock();
    let mut lead = GraphLead::new(target, playback_at);
    move |data| {
        let now = clock();
        let dropped = meters.input_dropped.load(Relaxed);
        let available = ring.slots();
        let frames = data.len();
        let mut a = frames;
        let mut b = HOP;
        while a != 0 {
            (a, b) = (b % a, a);
        }
        let needed = (frames + HOP.saturating_sub(b) + HOP).max(2 * HOP);
        // Re-prime if the graph wakes after suspension or a capture overrun.
        if now.duration_since(playback_at) > Duration::from_millis(150) || input_dropped != dropped
        {
            if let Ok(chunk) = ring.read_chunk(available.saturating_sub(HOP)) {
                chunk.commit_all();
            }
            late = LateAudio::default();
            primed = false;
            target = 2 * HOP;
            lead = GraphLead::new(target, now);
        }
        let next_target = lead.observe(needed, now);
        if next_target > target {
            primed = false;
        }
        let smaller_target = next_target < target;
        target = next_target;
        input_dropped = dropped;
        playback_at = now;
        meters.playback_frames.fetch_add(frames as u32, Relaxed);
        late.discard(&mut ring);
        primed |= ring.slots() >= target;
        if primed {
            // Same-clock streams cannot drain excess lead on their own.
            let queued = ring.slots();
            if smaller_target || queued > target + 3 * HOP {
                let trim = queued.saturating_sub(target);
                if trim > 0
                    && let Ok(chunk) = ring.read_chunk(trim)
                {
                    chunk.commit_all();
                    meters.output_dropped.fetch_add(trim as u32, Relaxed);
                }
            }
            let (played, missing) = ring.pop_partial_slice(data);
            for sample in played {
                *sample = sample.clamp(-1.0, 1.0);
            }
            if !missing.is_empty() {
                missing.fill(0.0);
                meters.underruns.fetch_add(1, Relaxed);
            }
            if late.complete_period(missing.len()) {
                primed = false;
            }
        } else {
            data.fill(0.0);
        }
        if meters.enabled.load(Relaxed) {
            let power: f32 = data.iter().map(|sample| sample * sample).sum();
            meters.output.store(
                db_from_power(power / frames.max(1) as f32).to_bits(),
                Relaxed,
            );
        }
    }
}

#[cfg(all(test, native_pipewire))]
#[test]
fn pipewire_render_discards_late_samples_and_recovers_after_a_lost_quantum() -> Result<()> {
    let (mut output, input) = RingBuffer::new(8 * HOP);
    let meters = Arc::new(Meters::new());
    let mut render = pipewire_playback(input, meters, Instant::now);
    let mut data = [0.0; HOP];

    output.push_entire_slice(&[0.1; 2 * HOP])?;
    render(&mut data);
    render(&mut data);

    render(&mut data);
    assert_eq!(data, [0.0; HOP]);
    output.push_entire_slice(&[0.3; HOP])?;
    output.push_entire_slice(&[0.4; HOP])?;
    render(&mut data);
    assert_eq!(data, [0.4; HOP]);

    render(&mut data);
    output.push_entire_slice(&[0.5; HOP])?;
    render(&mut data);
    assert_eq!(data, [0.0; HOP]);
    output.push_entire_slice(&[0.6; 2 * HOP])?;
    render(&mut data);
    assert_eq!(data, [0.6; HOP]);
    Ok(())
}

#[cfg(all(test, native_pipewire))]
#[test]
fn pipewire_render_releases_excess_lead_after_a_quantum_decrease() -> Result<()> {
    let meters = Arc::new(Meters::new());
    let (mut output, input) = RingBuffer::new(8 * HOP);
    let simulated_ms = Arc::new(AtomicU32::new(0));
    let clock = {
        let simulated_ms = simulated_ms.clone();
        let start = Instant::now();
        move || start + Duration::from_millis(u64::from(simulated_ms.load(Relaxed)))
    };
    let mut render = pipewire_playback(input, meters.clone(), clock);
    output.push_entire_slice(&[0.25; 5 * HOP])?;
    let mut large = [0.0; 4 * HOP];
    render(&mut large);
    assert_eq!(large, [0.25; 4 * HOP]);

    let mut small = [0.0; HOP];
    for i in 1..=201 {
        output.push_entire_slice(&[0.25; HOP])?;
        if i == 1 {
            output.push_entire_slice(&[0.25; 3 * HOP])?;
        }
        simulated_ms.store(i * 10, Relaxed);
        render(&mut small);
        assert_eq!(small, [0.25; HOP]);
        if i < 200 {
            assert_eq!(meters.output_dropped.load(Relaxed), 0);
        }
    }

    assert_eq!(meters.output_dropped.load(Relaxed), (3 * HOP) as u32);
    assert_eq!(meters.underruns.load(Relaxed), 0);
    assert_eq!(output.slots(), 7 * HOP);
    Ok(())
}

fn playback<T>(
    device: &Device,
    config: StreamConfig,
    input: Consumer<f32>,
    meters: Arc<Meters>,
    errors: SyncSender<anyhow::Error>,
) -> Result<AudioStream>
where
    T: SizedSample + FromSample<f32> + 'static,
{
    let mut callback = playback_audio(
        input,
        meters.clone(),
        config.channels as usize,
        config.sample_rate as usize,
        None,
        cfg!(target_os = "windows"),
    );
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], _| callback(data),
        move |error| report_error(error, "Output", &meters, &errors),
        Some(Duration::from_secs(2)),
    )?;
    stream.play().context("Start output")?;
    Ok(AudioStream::Cpal { _stream: stream })
}

fn playback_audio<T>(
    mut input: Consumer<f32>,
    meters: Arc<Meters>,
    channels: usize,
    rate: usize,
    period: Option<usize>,
    discard_late: bool,
) -> impl FnMut(&mut [T]) + Send
where
    T: SizedSample + FromSample<f32>,
{
    let mut primed = false;
    let start = Instant::now();
    let mut buffer = PlaybackQueue::new(rate, period, start);
    let mut late = LateAudio::default();
    let mut captured_drops = meters.input_dropped.load(Relaxed);
    let mut playback_at = start;
    meters
        .playback_target
        .store(buffer.target() as u32, Relaxed);
    move |data| {
        data.fill(T::EQUILIBRIUM);
        let frames = data.len() / channels;
        meters.playback_frames.fetch_add(frames as u32, Relaxed);
        let now = Instant::now();
        if discard_late {
            let dropped = meters.input_dropped.load(Relaxed);
            if now.duration_since(playback_at) > Duration::from_millis(150)
                || dropped != captured_drops
            {
                // Capture may have lost samples while the stream was suspended.
                late = LateAudio::default();
                primed = false;
                let stale = input.slots().saturating_sub(rate / 100);
                if let Ok(chunk) = input.read_chunk(stale) {
                    chunk.commit_all();
                    meters.output_dropped.fetch_add(stale as u32, Relaxed);
                }
            }
            captured_drops = dropped;
            playback_at = now;
            late.discard(&mut input);
        }
        let available = input.slots();
        let target = buffer.observe(frames, now);
        meters.playback_target.store(target as u32, Relaxed);
        if !primed {
            primed = available >= target;
        }
        let measure = meters.enabled.load(Relaxed);
        let mut power = 0.0;
        if primed {
            let stale_margin_ms = if discard_late { 30 } else { 45 };
            let surplus = if available > target + rate * stale_margin_ms / 1_000 {
                // Reclaim stale queued audio after a stall in one pass.
                available.saturating_sub(target.max(frames))
            } else {
                0
            };
            if surplus > 0
                && let Ok(old) = input.read_chunk(surplus)
            {
                old.commit_all();
                meters.output_dropped.fetch_add(surplus as u32, Relaxed);
            }
            let take = (available - surplus).min(frames);
            if let Ok(chunk) = input.read_chunk(take) {
                let (first, second) = chunk.as_slices();
                for (frame, &sample) in data
                    .chunks_exact_mut(channels)
                    .zip(first.iter().chain(second))
                {
                    let sample = sample.clamp(-1.0, 1.0);
                    if measure {
                        power += sample * sample;
                    }
                    frame.fill(T::from_sample(sample));
                }
                chunk.commit_all();
            }
            let missing = frames - take;
            if missing > 0 {
                meters.underruns.fetch_add(1, Relaxed);
            }
            let rebuffer = if discard_late {
                late.complete_period(missing)
            } else {
                missing > 0
            };
            if rebuffer {
                primed = false;
                meters
                    .playback_target
                    .store(buffer.underrun(now) as u32, Relaxed);
            }
        }
        if measure {
            meters.output.store(
                db_from_power(power / frames.max(1) as f32).to_bits(),
                Relaxed,
            );
        }
    }
}

#[cfg(test)]
#[test]
fn playback_recovers_to_its_target_after_a_stall() -> Result<()> {
    let meters = Arc::new(Meters::new());
    let (mut output, input) = RingBuffer::new(4_000);
    let mut playback = playback_audio(input, meters.clone(), 1, 48_000, None, false);
    let target = meters.playback_target.load(Relaxed) as usize;
    output.push_entire_slice(&[0.0; 2_400])?;
    output.push_entire_slice(&vec![0.25; target])?;

    let mut samples = [0.0_f32; 480];
    playback(&mut samples);
    assert_eq!(samples, [0.25; 480]);
    assert_eq!(meters.output_dropped.load(Relaxed), 2_400);
    assert_eq!(meters.underruns.load(Relaxed), 0);
    Ok(())
}

#[cfg(test)]
#[test]
fn deadline_playback_resumes_after_an_isolated_miss_and_a_capture_gap() -> Result<()> {
    let meters = Arc::new(Meters::new());
    let (mut output, input) = RingBuffer::new(8 * HOP);
    let mut render = playback_audio(input, meters.clone(), 2, RATE, Some(HOP), true);
    let mut stereo = [0.0_f32; HOP * 2];

    output.push_entire_slice(&[0.1; HOP * 2])?;
    render(&mut stereo);
    render(&mut stereo);

    render(&mut stereo);
    assert_eq!(stereo, [0.0; HOP * 2]);
    output.push_entire_slice(&[0.2; HOP])?;
    output.push_entire_slice(&[0.3; HOP])?;
    render(&mut stereo);
    assert_eq!(stereo, [0.3; HOP * 2]);

    render(&mut stereo);
    output.push_entire_slice(&[0.4; HOP])?;
    render(&mut stereo);
    assert_eq!(stereo, [0.0; HOP * 2]);
    let target = meters.playback_target.load(Relaxed) as usize;
    output.push_entire_slice(&vec![0.5; target])?;
    render(&mut stereo);
    assert_eq!(stereo, [0.5; HOP * 2]);
    assert_eq!(meters.underruns.load(Relaxed), 3);
    Ok(())
}
