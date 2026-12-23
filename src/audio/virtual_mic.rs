//! Owns the Linux audio-server modules for the lifetime of an armed session.
//! The control socket is separate from the audio streams.

use std::{
    env,
    ffi::{CStr, CString},
    fs::{self, File, OpenOptions},
    io::{self, BufReader, Read},
    net::Shutdown,
    os::unix::{fs::OpenOptionsExt, net::UnixStream},
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use cpal::{DeviceId, HostId};
use pulseaudio::protocol::{
    self, AuthParams, AuthReply, Command, CommandTag, GetSinkInfo, GetSourceInfo, LoadModuleParams,
    ModuleInfo, Prop, Props, ProtocolError, PulseError, SetClientNameReply, SinkInfo, SourceInfo,
    SourceOutputInfo, SubscriptionMask, TagStructRead, TagStructReader,
};

use super::ListenerSignal;

pub const LABEL: &str = "NoiseTrim Microphone";
// Keep the system identifiers stable across upgrades so recorders keep their device selection.
pub const SOURCE: &str = "mic_cleaner_input";
pub const SINK: &str = "mic_cleaner_tunnel";
pub const SINK_MONITOR: &str = "mic_cleaner_tunnel.monitor";
pub const POLL_INTERVAL: Duration = Duration::from_millis(100);
const SINK_ARGS: &str = "sink_name=mic_cleaner_tunnel rate=48000 channels=1 channel_map=mono sink_properties=device.description=NoiseTrim_Tunnel";
const SINK_ARGS_CAPPED: &str = "sink_name=mic_cleaner_tunnel rate=48000 channels=1 channel_map=mono sink_properties=device.description=NoiseTrim_Tunnel norewinds=true";
const SOURCE_ARGS: &str = "master=mic_cleaner_tunnel.monitor source_name=mic_cleaner_input channels=1 channel_map=mono source_properties='device.description=\"NoiseTrim Microphone\"'";

const LEGACY_SINK_ARGS: &str = "sink_name=mic_cleaner_tunnel rate=48000 channels=1 channel_map=mono sink_properties=device.description=Mic_Cleaner_Tunnel";
const LEGACY_SINK_ARGS_CAPPED: &str = "sink_name=mic_cleaner_tunnel rate=48000 channels=1 channel_map=mono sink_properties=device.description=Mic_Cleaner_Tunnel norewinds=true";
const LEGACY_SOURCE_ARGS: &str = "master=mic_cleaner_tunnel.monitor source_name=mic_cleaner_input channels=1 channel_map=mono source_properties='device.description=\"Mic Cleaner Virtual Mic\"'";

struct Control {
    socket: BufReader<UnixStream>,
    version: u16,
    sequence: u32,
}

impl Control {
    fn connect() -> Result<Self> {
        let path = pulseaudio::socket_path_from_env()
            .ok_or_else(|| cpal::Error::from(cpal::ErrorKind::HostUnavailable))
            .context(
                "Start PulseAudio or PipeWire's PulseAudio service to use the virtual microphone",
            )?;
        let stream = UnixStream::connect(&path)
            .with_context(|| format!("Connect to audio server at {}", path.display()))?;
        stream.set_read_timeout(Some(Duration::from_secs(1)))?;
        stream.set_write_timeout(Some(Duration::from_secs(1)))?;
        let mut control = Self {
            socket: BufReader::new(stream),
            version: protocol::MAX_VERSION,
            sequence: 0,
        };
        let cookie = pulseaudio::cookie_path_from_env()
            .and_then(|path| fs::read(path).ok())
            .unwrap_or_else(|| vec![0; 256]);
        let auth: AuthReply = control.query(Command::Auth(AuthParams {
            version: control.version,
            supports_shm: false,
            supports_memfd: false,
            cookie,
        }))?;
        control.version = control.version.min(auth.version);
        let mut props = Props::new();
        props.set(Prop::ApplicationName, CString::from(c"NoiseTrim tunnel"));
        let _: SetClientNameReply = control.query(Command::SetClientName(props))?;
        Ok(control)
    }

    fn send(&mut self, command: Command) -> Result<()> {
        self.sequence = self.sequence.wrapping_add(1);
        protocol::write_command_message(
            self.socket.get_mut(),
            self.sequence,
            &command,
            self.version,
        )?;
        Ok(())
    }

    fn read_packet(&mut self) -> Result<Vec<u8>> {
        let descriptor = protocol::read_descriptor(&mut self.socket)?;
        ensure!(
            descriptor.channel == u32::MAX
                && descriptor.length <= protocol::MAX_MEMBLOCKQ_LENGTH as u32,
            "Invalid audio-server control packet"
        );
        let mut bytes = vec![0; descriptor.length as usize];
        self.socket.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn reply<T>(
        &mut self,
        parse: impl FnOnce(&mut TagStructReader<'_>) -> Result<T>,
    ) -> Result<Option<T>> {
        let bytes = self.read_packet()?;
        let mut payload = bytes.as_slice();
        let mut reader = TagStructReader::new(&mut payload, self.version);
        let tag: CommandTag = reader.read_enum()?;
        ensure!(
            reader.read_u32()? == self.sequence,
            "Unexpected audio-server reply sequence"
        );
        match tag {
            CommandTag::Error => {
                let error: PulseError = reader.read_enum()?;
                Err(protocol::ProtocolError::ServerError(error).into())
            }
            CommandTag::Reply if reader.has_data_left()? => parse(&mut reader).map(Some),
            CommandTag::Reply => Ok(None),
            _ => bail!("Unexpected audio-server reply {tag:?}"),
        }
    }

    fn query<T: TagStructRead>(&mut self, command: Command) -> Result<T> {
        self.send(command)?;
        self.reply(|reader| Ok(reader.read()?))?
            .context("Empty audio-server reply")
    }

    fn list<T: TagStructRead>(&mut self, command: Command) -> Result<Vec<T>> {
        self.send(command)?;
        let entries = self.reply(|reader| {
            let mut entries = Vec::new();
            while reader.has_data_left()? {
                entries.push(reader.read()?);
            }
            Ok(entries)
        })?;
        Ok(entries.unwrap_or_default())
    }

    fn has_recorders(&mut self, source_index: u32) -> Result<bool> {
        let streams: Vec<SourceOutputInfo> = self.list(Command::GetSourceOutputInfoList)?;
        Ok(streams
            .iter()
            .any(|stream| stream.source_index == source_index && !stream.corked))
    }

    fn source(&mut self, name: &CStr) -> Result<SourceInfo> {
        self.query(Command::GetSourceInfo(GetSourceInfo {
            index: None,
            name: Some(name.to_owned()),
        }))
    }

    fn sink(&mut self, name: &CStr) -> Result<SinkInfo> {
        self.query(Command::GetSinkInfo(GetSinkInfo {
            index: None,
            name: Some(name.to_owned()),
        }))
    }

    fn load(&mut self, name: &CStr, arguments: &str) -> Result<u32> {
        self.send(Command::LoadModule(LoadModuleParams {
            name: name.into(),
            arguments: Some(CString::new(arguments)?),
        }))?;
        self.reply(|reader| Ok(reader.read_u32()?))?
            .context("Missing audio module ID")
    }

    fn unload(&mut self, module: u32) -> Result<()> {
        self.send(Command::UnloadModule(module))?;
        self.reply(|_| Ok(()))?;
        Ok(())
    }
}

struct ListenerEvents {
    socket: UnixStream,
    reader: Option<JoinHandle<()>>,
}

impl ListenerEvents {
    fn subscribe(signal: &Arc<ListenerSignal>) -> Result<Self> {
        // Keep asynchronous events off the synchronous control connection.
        let mut control = Control::connect()?;
        control.send(Command::Subscribe(
            SubscriptionMask::SOURCE_OUTPUT | SubscriptionMask::SOURCE,
        ))?;
        control.reply(|_| Ok(()))?;
        control.socket.get_ref().set_read_timeout(None)?;
        let socket = control.socket.get_ref().try_clone()?;
        let signal = signal.clone();
        let reader = thread::Builder::new()
            .name("noisetrim-listeners".into())
            .spawn(move || {
                while let Ok(packet) = control.read_packet() {
                    let mut payload = packet.as_slice();
                    let mut reader = TagStructReader::new(&mut payload, control.version);
                    if matches!(
                        reader.read_enum::<CommandTag>(),
                        Ok(CommandTag::SubscribeEvent)
                    ) {
                        signal.notify();
                    }
                }
                signal.notify();
            })?;
        Ok(Self {
            socket,
            reader: Some(reader),
        })
    }

    fn poll_interval(events: Option<&Self>) -> Duration {
        if events
            .and_then(|events| events.reader.as_ref())
            .is_some_and(|reader| !reader.is_finished())
        {
            Duration::from_secs(1)
        } else {
            POLL_INTERVAL
        }
    }
}

impl Drop for ListenerEvents {
    fn drop(&mut self) {
        let _ = self.socket.shutdown(Shutdown::Both);
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// Resolve the monitor for the selected speaker sink, using audio-server metadata.
pub(super) fn monitor_source(sink: &DeviceId) -> Result<DeviceId> {
    let mut control = Control::connect()?;
    let name = control
        .sink(&CString::new(sink.id())?)?
        .monitor_source_name
        .context("The speaker has no monitor source")?;
    Ok(DeviceId::new(HostId::PulseAudio, name.into_string()?))
}

/// PulseAudio can move or stop an active stream without a CPAL error callback.
pub(super) struct StreamDevices {
    control: Control,
    source: Option<(CString, u32)>,
    sink: Option<(CString, u32)>,
    check_at: Instant,
}

impl StreamDevices {
    pub(super) fn new(input: &DeviceId, output: &DeviceId) -> Result<Option<Self>> {
        let source = (input.host() == HostId::PulseAudio)
            .then(|| CString::new(input.id()))
            .transpose()?;
        let sink = (output.host() == HostId::PulseAudio)
            .then(|| CString::new(output.id()))
            .transpose()?;
        if source.is_none() && sink.is_none() {
            return Ok(None);
        }
        let mut control = Control::connect()?;
        let source = source
            .map(|name| control.source(&name).map(|info| (name, info.index)))
            .transpose()?;
        let sink = sink
            .map(|name| control.sink(&name).map(|info| (name, info.index)))
            .transpose()?;
        Ok(Some(Self {
            control,
            source,
            sink,
            check_at: Instant::now() + Duration::from_secs(1),
        }))
    }

    pub(super) fn check(&mut self, now: Instant) -> Result<()> {
        if now < self.check_at {
            return Ok(());
        }
        self.check_at = now + Duration::from_secs(1);
        if let Some((name, index)) = &self.source
            && self.control.source(name)?.index != *index
        {
            return Err(cpal::Error::from(cpal::ErrorKind::StreamInvalidated).into());
        }
        if let Some((name, index)) = &self.sink
            && self.control.sink(name)?.index != *index
        {
            return Err(cpal::Error::from(cpal::ErrorKind::StreamInvalidated).into());
        }
        Ok(())
    }
}

pub(super) struct CaptureWatch {
    control: Control,
    source: CString,
    events: Option<ListenerEvents>,
}

impl CaptureWatch {
    pub(super) fn for_input(input: &str, signal: &Arc<ListenerSignal>) -> Result<Self> {
        let id: DeviceId = input.parse()?;
        ensure!(
            id.host() == HostId::PulseAudio,
            "Choose a PulseAudio recording device"
        );
        Ok(Self {
            control: Control::connect()?,
            source: CString::new(id.id())?,
            events: ListenerEvents::subscribe(signal).ok(),
        })
    }

    pub(super) fn is_listened_to(&mut self) -> Result<bool> {
        // PulseAudio can assign a different index when the same device returns.
        let source = self.control.source(&self.source)?;
        self.control.has_recorders(source.index)
    }

    pub(super) fn poll_interval(&self) -> Duration {
        ListenerEvents::poll_interval(self.events.as_ref())
    }
}

pub struct VirtualMic {
    control: Control,
    sink_module: Option<u32>,
    source_module: Option<u32>,
    source_index: u32,
    listener_events: Option<ListenerEvents>,
    _owner: File,
}

impl VirtualMic {
    pub fn new() -> Result<Self> {
        let runtime = env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .context("XDG_RUNTIME_DIR is required for virtual microphone ownership")?;
        let owner = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(runtime.join("mic-cleaner-audio.lock"))?;
        owner
            .try_lock()
            .context("Another app instance owns the virtual microphone")?;
        let mut control = Control::connect()?;

        // Recover only modules created with this application's reserved names and arguments.
        let modules: Vec<ModuleInfo> = control.list(Command::GetModuleInfoList)?;
        for (name, args) in [
            (c"module-remap-source", SOURCE_ARGS),
            (c"module-remap-source", LEGACY_SOURCE_ARGS),
            (c"module-null-sink", SINK_ARGS),
            (c"module-null-sink", SINK_ARGS_CAPPED),
            (c"module-null-sink", LEGACY_SINK_ARGS),
            (c"module-null-sink", LEGACY_SINK_ARGS_CAPPED),
        ] {
            for module in &modules {
                if module.name.as_c_str() == name
                    && module
                        .argument
                        .as_ref()
                        .is_some_and(|arg| arg.to_bytes() == args.as_bytes())
                {
                    control
                        .unload(module.index)
                        .context("Remove stale virtual microphone module")?;
                }
            }
        }

        let mut endpoint = Self {
            control,
            sink_module: None,
            source_module: None,
            source_index: 0,
            listener_events: None,
            _owner: owner,
        };
        // PulseAudio can cap the null sink to 50 ms. PipeWire rejects this
        // PulseAudio-specific option and uses its own scheduling quantum.
        let sink = match endpoint.control.load(c"module-null-sink", SINK_ARGS_CAPPED) {
            Err(error)
                if matches!(
                    error.downcast_ref::<protocol::ProtocolError>(),
                    Some(protocol::ProtocolError::ServerError(_))
                ) =>
            {
                endpoint.control.load(c"module-null-sink", SINK_ARGS)
            }
            result => result,
        };
        endpoint.sink_module = Some(sink.context("Create virtual audio sink")?);
        endpoint.source_module = Some(
            endpoint
                .control
                .load(c"module-remap-source", SOURCE_ARGS)
                .context("Create virtual microphone source")?,
        );
        let source_name = CString::new(SOURCE)?;
        // PipeWire exports the node asynchronously after acknowledging load.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            match endpoint.control.source(&source_name) {
                Ok(source) => {
                    endpoint.source_index = source.index;
                    break;
                }
                Err(error)
                    if matches!(
                        error.downcast_ref::<protocol::ProtocolError>(),
                        Some(protocol::ProtocolError::ServerError(PulseError::NoEntity))
                    ) && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(error) => return Err(error).context("Find the registered virtual microphone"),
            }
        }
        Ok(endpoint)
    }

    pub fn sink_id(&self) -> DeviceId {
        DeviceId::new(HostId::PulseAudio, SINK)
    }

    pub fn check(&mut self) -> Result<()> {
        let source = self.control.source(c"mic_cleaner_input")?;
        if source.index != self.source_index {
            return Err(cpal::Error::from(cpal::ErrorKind::StreamInvalidated).into());
        }
        Ok(())
    }

    pub fn is_listened_to(&mut self) -> Result<bool> {
        self.control.has_recorders(self.source_index)
    }

    pub(super) fn watch_listener(&mut self, signal: &Arc<ListenerSignal>) {
        self.listener_events = ListenerEvents::subscribe(signal).ok();
    }

    pub(super) fn poll_interval(&self) -> Duration {
        ListenerEvents::poll_interval(self.listener_events.as_ref())
    }
}

pub(super) fn can_reconnect(error: &anyhow::Error) -> bool {
    if matches!(
        error.downcast_ref::<ProtocolError>(),
        Some(
            ProtocolError::Timeout
                | ProtocolError::ServerError(
                    PulseError::NoEntity
                        | PulseError::ConnectionRefused
                        | PulseError::ConnectionTerminated
                        | PulseError::Timeout
                        | PulseError::Killed
                )
        )
    ) {
        return true;
    }
    error.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|error| {
            matches!(
                error.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::NotConnected
                    | io::ErrorKind::TimedOut
                    | io::ErrorKind::WouldBlock
                    | io::ErrorKind::UnexpectedEof
            )
        })
    })
}

impl Drop for VirtualMic {
    fn drop(&mut self) {
        for module in [self.source_module, self.sink_module].into_iter().flatten() {
            if let Err(error) = self.control.unload(module) {
                eprintln!("Remove NoiseTrim audio module {module}: {error:#}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::atomic::{AtomicU32, Ordering},
        thread,
        time::Instant,
    };

    use cpal::traits::{DeviceTrait, StreamTrait};
    use pulseaudio::protocol::SinkInputInfo;

    use super::*;
    use crate::{
        audio::{Route, Session, State, find_device},
        dsp::{FLOOR_DB, Params},
    };

    fn wait_for(mut condition: impl FnMut() -> Result<bool>) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(8);
        while Instant::now() < deadline {
            if condition()? {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(25));
        }
        bail!("Virtual microphone did not reach the expected state")
    }

    #[test]
    #[ignore = "requires an isolated PulseAudio server and a source playing the speech fixture"]
    fn reconnects_the_selected_output_when_it_returns() -> Result<()> {
        let input = env::var("NOISETRIM_TEST_INPUT")?;
        let mut server = Control::connect()?;
        let sink_name = "noisetrim_recovery_test";
        let sink_args = format!("sink_name={sink_name} rate=48000 channels=1 channel_map=mono");
        let params = Params::default();
        let mut session = Session::start(
            input,
            Route::Hardware(format!("pulseaudio:{sink_name}")),
            params,
            || {},
        )?;
        let wait_state = |session: &mut Session, state| {
            wait_for(|| {
                session.update(params);
                ensure!(session.state != State::Failed, "{:?}", session.error);
                Ok(session.state == state)
            })
        };
        wait_state(&mut session, State::Reconnecting).context("Wait for the missing output")?;
        let sink = server.load(c"module-null-sink", &sink_args)?;
        wait_state(&mut session, State::Running).context("Open the output when it appears")?;
        wait_for(|| Ok(session.output_db() > -48.0)).context("Play the input fixture")?;

        server.unload(sink)?;
        wait_state(&mut session, State::Reconnecting).context("Detect the disconnected output")?;
        let recorders: Vec<SourceOutputInfo> = server.list(Command::GetSourceOutputInfoList)?;
        assert!(
            recorders.is_empty(),
            "Capture stayed open while the output was missing"
        );

        let sink = server.load(c"module-null-sink", &sink_args)?;
        wait_state(&mut session, State::Running).context("Resume on the same output")?;
        wait_for(|| Ok(session.output_db() > -48.0))
            .context("Play audio again after reconnecting")?;
        drop(session);
        server.unload(sink)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an isolated audio server and an input playing the speech fixture"]
    fn virtual_mic_opens_capture_only_for_uncorked_listeners() -> Result<()> {
        let input = env::var("NOISETRIM_TEST_INPUT")
            .or_else(|_| env::var("MIC_CLEANER_TEST_INPUT"))
            .context("Set NOISETRIM_TEST_INPUT to the CPAL test source ID")?;
        let mut server = Control::connect()?;
        let input_name = input.parse::<DeviceId>()?.id().to_owned();
        let physical: SourceInfo = server.query(Command::GetSourceInfo(GetSourceInfo {
            index: None,
            name: Some(CString::new(input_name)?),
        }))?;
        let mut capture_server = Control::connect()?;
        let mut capture_count = || -> Result<usize> {
            let streams: Vec<SourceOutputInfo> =
                capture_server.list(Command::GetSourceOutputInfoList)?;
            Ok(streams
                .iter()
                .filter(|entry| entry.source_index == physical.index)
                .count())
        };
        let mut playback_server = Control::connect()?;
        let mut playback_count = || -> Result<usize> {
            let streams: Vec<SinkInputInfo> =
                playback_server.list(Command::GetSinkInputInfoList)?;
            Ok(streams.len())
        };

        ensure!(
            capture_count()? == 0 && playback_count()? == 0,
            "Use an isolated test server with no prior audio streams"
        );
        let params = Params::default();
        let wait_state = |session: &mut Session, state| {
            wait_for(|| {
                session.update(params);
                ensure!(session.state != State::Failed, "{:?}", session.error);
                Ok(session.state == state)
            })
        };
        let mut session = Session::start(input.clone(), Route::VirtualMic, params, || {})?;
        wait_state(&mut session, State::WaitingForListener)
            .context("Wait for the virtual source to register")?;
        let notifications = ListenerSignal::new();
        let _events = ListenerEvents::subscribe(&notifications)?;
        ensure!(
            capture_count()? == 0 && playback_count()? == 0,
            "Audio streams opened before an app started recording"
        );

        let endpoint = find_device(&DeviceId::new(HostId::PulseAudio, SOURCE))?;
        ensure!(
            endpoint.to_string() == LABEL,
            "Unexpected virtual microphone display name: {endpoint}"
        );
        let config = cpal::StreamConfig {
            sample_rate: 48_000,
            channels: 1,
            buffer_size: cpal::BufferSize::Fixed(480),
        };
        let frames_with_signal = std::sync::Arc::new(AtomicU32::new(0));
        let received = frames_with_signal.clone();
        let client = endpoint.build_input_stream(
            config,
            move |samples: &[f32], _| {
                let present = samples.iter().filter(|sample| sample.abs() > 0.005).count();
                received.fetch_add(present as u32, Ordering::Relaxed);
            },
            |error| eprintln!("test listener: {error}"),
            Some(Duration::from_secs(2)),
        )?;
        thread::sleep(POLL_INTERVAL * 2);
        session.update(params);
        ensure!(
            session.state == State::WaitingForListener
                && capture_count()? == 0
                && playback_count()? == 0,
            "A corked listener opened audio streams"
        );
        // A restart needs a fresh check, even when the last UI state was idle.
        assert!(!session.hold_if_idle());
        wait_for(|| Ok(session.hold_if_idle())).context("Confirm an idle virtual microphone")?;
        session.release_idle();
        notifications.take();
        let started_at = Instant::now();
        client.play()?;
        wait_for(|| Ok(notifications.take())).context("Receive the listener start notification")?;
        // Leave the UI's waiting state stale while the worker starts recording.
        wait_for(|| Ok(capture_count()? == 1))?;
        assert!(session.state == State::WaitingForListener);
        assert!(!session.hold_if_idle());
        wait_state(&mut session, State::Running).context("Wait for active listener")?;
        assert!(!session.hold_if_idle());
        eprintln!("Virtual microphone started in {:?}", started_at.elapsed());
        ensure!(
            started_at.elapsed() < Duration::from_millis(500),
            "Slow listener activation"
        );
        ensure!(
            capture_count()? == 1,
            "No capture stream for active recording"
        );
        let mut max_in = -72.0_f32;
        wait_for(|| {
            session.update(params);
            ensure!(session.state == State::Running, "Audio stopped: {:?}", session.error);
            while let Ok(levels) = session.levels.pop() {
                max_in = max_in.max(levels.stages[0][0]);
            }
            Ok(frames_with_signal.load(Ordering::Relaxed) > 2_400)
        }).with_context(|| {
            format!(
                "Receive cleaned signal, got {} samples, input peaked at {max_in:.1} dBFS, dropouts {:?}",
                frames_with_signal.load(Ordering::Relaxed), session.dropouts()
            )
        })?;

        // Let any notifications from NoiseTrim opening its own streams settle.
        thread::sleep(POLL_INTERVAL);
        notifications.take();
        let paused_at = Instant::now();
        client.pause()?;
        wait_for(|| Ok(notifications.take())).context("Receive the listener pause notification")?;
        wait_state(&mut session, State::WaitingForListener)
            .context("Wait for the paused listener to release audio streams")?;
        eprintln!("Virtual microphone stopped in {:?}", paused_at.elapsed());
        ensure!(
            paused_at.elapsed() < Duration::from_millis(500),
            "Slow listener release"
        );
        wait_for(|| Ok(capture_count()? == 0 && playback_count()? == 0))?;

        wait_for(|| Ok(session.hold_if_idle())).context("Recheck after the listener pauses")?;
        session.release_idle();
        client.play()?;
        wait_state(&mut session, State::Running).context("Wait for active listener")?;
        drop(client);
        wait_state(&mut session, State::WaitingForListener)
            .context("Wait for the virtual source to register")?;
        wait_for(|| Ok(capture_count()? == 0 && playback_count()? == 0))?;

        session.stop();
        wait_for(|| {
            session.update(params);
            Ok(session.is_finished())
        })?;
        let sources: Vec<SourceInfo> = server.list(Command::GetSourceInfoList)?;
        ensure!(
            sources
                .iter()
                .all(|source| source.name.to_bytes() != SOURCE.as_bytes()),
            "Virtual mic persisted after stop"
        );

        let without_gain = Params {
            output_gain_db: 0,
            ..params
        };
        let mut session = Session::start_listening(input, without_gain, || {})?;
        wait_for(|| {
            session.update(without_gain);
            ensure!(session.state != State::Failed, "{:?}", session.error);
            Ok(session.state == State::Running
                && capture_count()? == 1
                && playback_count()? == 1
                && session.output_db() > -48.0)
        })
        .context("Start local playback at unity gain")?;
        while session.levels.pop().is_ok() {}
        let with_gain = Params {
            output_gain_db: 6,
            ..params
        };
        wait_for(|| {
            session.update(with_gain);
            ensure!(session.state != State::Failed, "{:?}", session.error);
            Ok(session.state == State::Running
                && capture_count()? == 1
                && playback_count()? == 1
                && session.levels.pop().is_ok())
        })
        .context("Change output level while local playback is running")?;
        wait_for(|| {
            session.update(with_gain);
            ensure!(
                session.state == State::Running,
                "Test playback stopped during metering"
            );
            Ok(session.output_db() > -60.0)
        })
        .context("Display the live output level through local playback")?;
        let sources: Vec<SourceInfo> = server.list(Command::GetSourceInfoList)?;
        ensure!(
            sources
                .iter()
                .all(|source| source.name.to_bytes() != SOURCE.as_bytes()),
            "Local playback registered the virtual microphone"
        );
        session.set_metering(false);
        thread::sleep(POLL_INTERVAL);
        while session.levels.pop().is_ok() {}
        thread::sleep(POLL_INTERVAL);
        ensure!(
            session.levels.pop().is_err() && session.output_db() == FLOOR_DB,
            "Metering continued while hidden"
        );
        ensure!(capture_count()? == 1 && playback_count()? == 1);
        session.stop();
        wait_for(|| {
            session.update(with_gain);
            Ok(session.is_finished() && capture_count()? == 0 && playback_count()? == 0)
        })?;
        Ok(())
    }
}
