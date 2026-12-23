mod install;

use std::{
    env,
    fs::File,
    io::{self, Read, Seek},
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use ring::digest::{self, SHA256};
use semver::Version;
use serde::Deserialize;
use ureq::{
    config::RedirectAuthHeaders,
    tls::{RootCerts, TlsConfig},
};

pub(crate) use install::handle_startup;

const GITHUB_REPOSITORY: &str = match option_env!("GITHUB_REPOSITORY") {
    Some(repository) => repository,
    None => "Drakicy/NoiseTrim",
};
const CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
const MAX_ASSET_BYTES: u64 = 256 * 1024 * 1024;
// Keep this distinct from the fixed-layout ZIP requested by 1.3.1–1.4.0.
const WINDOWS_ZIP: &str = "-windows-x64-portable.zip";
const WINDOWS_PACKAGE_FILES: &[&str] = &[
    "resources/dpdfnet.onnx",
    "resources/dpdfnet-weights.f32.gz",
    "resources/echo-weights.f32",
    "LICENSES.txt",
];
const USER_AGENT: &str = concat!("NoiseTrim/", env!("CARGO_PKG_VERSION"));

pub fn releases_url() -> String {
    format!("https://github.com/{GITHUB_REPOSITORY}/releases")
}

fn release_api_url() -> String {
    format!("https://api.github.com/repos/{GITHUB_REPOSITORY}/releases")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Platform {
    Linux,
    Windows,
}

impl Platform {
    fn current() -> Option<Self> {
        match (env::consts::OS, env::consts::ARCH) {
            ("linux", "x86_64") => Some(Self::Linux),
            ("windows", "x86_64") => Some(Self::Windows),
            _ => None,
        }
    }

    fn version(self, tag: &str) -> Option<Version> {
        let prefix = match self {
            Self::Linux => "linux-v",
            Self::Windows => "windows-v",
        };
        let version =
            Version::parse(tag.strip_prefix(prefix).or_else(|| tag.strip_prefix('v'))?).ok()?;
        version.pre.is_empty().then_some(version)
    }

    fn asset_suffixes(self) -> &'static [&'static str] {
        match self {
            Self::Linux => &["-linux-x86_64.tar.gz"],
            Self::Windows => &[WINDOWS_ZIP, "-windows-x64.exe"],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    pub version: Version,
    platform: Platform,
    asset: GitHubAsset,
    checksum: u64,
}

#[derive(Debug)]
pub enum Status {
    Idle,
    Checking,
    Current,
    Available(Update),
    Downloading(Update),
    Ready {
        update: Update,
        package: install::Prepared,
    },
    Restarting,
    AccessRequired,
    TryLater,
    Unavailable,
    Unsupported,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<GitHubAsset>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
struct GitHubAsset {
    id: u64,
    name: String,
}

enum Completion {
    Check(Status),
    Download(Result<install::Prepared>),
}

pub struct Updates {
    pub status: Status,
    pub error: Option<String>,
    result: Option<Receiver<Completion>>,
    next_check: Instant,
}

impl Default for Updates {
    fn default() -> Self {
        Self::new(env::var(install::ERROR_ENV).ok())
    }
}

impl Updates {
    fn new(error: Option<String>) -> Self {
        // A failed replacement relaunches the old version. Don't immediately
        // download the same build and put it into a restart loop.
        let next_check = if error.is_some() {
            Instant::now() + CHECK_INTERVAL
        } else {
            Instant::now()
        };
        Self {
            status: if Platform::current().is_some() {
                Status::Idle
            } else {
                Status::Unsupported
            },
            error,
            result: None,
            next_check,
        }
    }

    pub fn check(&mut self, wake_ui: impl FnOnce() + Send + 'static) {
        let Some(platform) = Platform::current() else {
            return;
        };
        if self.time_until_check().is_none() {
            return;
        }

        self.error = None;
        self.next_check = Instant::now() + CHECK_INTERVAL;
        if self.start(wake_ui, move || Completion::Check(check_github(platform))) {
            self.status = Status::Checking;
        } else {
            self.status = Status::Unavailable;
        }
    }

    pub fn download(&mut self, wake_ui: impl FnOnce() + Send + 'static) {
        self.download_with(wake_ui, download_github);
    }

    fn download_with(
        &mut self,
        wake_ui: impl FnOnce() + Send + 'static,
        download: impl FnOnce(&Update) -> Result<install::Prepared> + Send + 'static,
    ) {
        let Status::Available(update) = &self.status else {
            return;
        };
        let update = update.clone();
        let request = update.clone();
        self.error = None;
        if self.start(wake_ui, move || Completion::Download(download(&request))) {
            self.status = Status::Downloading(update);
        } else {
            self.error = Some("Could not start the download".into());
        }
    }

    fn start(
        &mut self,
        wake_ui: impl FnOnce() + Send + 'static,
        work: impl FnOnce() -> Completion + Send + 'static,
    ) -> bool {
        let (sender, receiver) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("noisetrim-updates".into())
            .spawn(move || {
                let _ = sender.send(work());
                wake_ui();
            });
        if worker.is_ok() {
            self.result = Some(receiver);
            true
        } else {
            false
        }
    }

    pub fn poll(&mut self, automatic: bool, wake_ui: impl FnOnce() + Send + 'static) {
        self.poll_with(automatic, wake_ui, download_github);
    }

    fn poll_with(
        &mut self,
        automatic: bool,
        wake_ui: impl FnOnce() + Send + 'static,
        download: impl FnOnce(&Update) -> Result<install::Prepared> + Send + 'static,
    ) {
        let Some(result) = self.result.take() else {
            return;
        };
        match result.try_recv() {
            Ok(Completion::Check(status)) => {
                self.status = status;
                // Only a fresh check may start an automatic download. A failed
                // or cancelled download stays available for a manual retry.
                if automatic && matches!(self.status, Status::Available(_)) {
                    self.download_with(wake_ui, download);
                }
            }
            Ok(Completion::Download(result)) => {
                let Status::Downloading(update) = &self.status else {
                    return;
                };
                let update = update.clone();
                self.status = match result {
                    Ok(package) => Status::Ready { update, package },
                    Err(error) => {
                        self.error = Some(format!("{error:#}"));
                        self.next_check = Instant::now() + CHECK_INTERVAL;
                        Status::Available(update)
                    }
                };
            }
            Err(TryRecvError::Disconnected) => self.status = Status::Unavailable,
            Err(TryRecvError::Empty) => self.result = Some(result),
        }
    }

    pub fn cancel_download(&mut self) {
        if let Status::Downloading(update) | Status::Ready { update, .. } = &self.status {
            // Dropping the receiver also discards a late result. Prepared owns
            // the temporary directory until the helper actually takes over.
            self.result = None;
            self.status = Status::Available(update.clone());
            // A continuous listener may have kept this queued for days.
            self.next_check = Instant::now() + CHECK_INTERVAL;
        }
    }

    pub fn install(&mut self, in_tray: bool) -> bool {
        let (update, package) = match std::mem::replace(&mut self.status, Status::Restarting) {
            Status::Ready { update, package } => (update, package),
            other => {
                self.status = other;
                return false;
            }
        };
        if let Err(error) = package.start(in_tray) {
            self.error = Some(format!("{error:#}"));
            self.status = Status::Available(update);
            self.next_check = Instant::now() + CHECK_INTERVAL;
            return false;
        }
        true
    }

    pub fn time_until_check(&self) -> Option<Duration> {
        (self.result.is_none()
            && !matches!(
                self.status,
                Status::Unsupported | Status::Ready { .. } | Status::Restarting
            ))
        .then(|| self.next_check.saturating_duration_since(Instant::now()))
    }
}

fn check_github(platform: Platform) -> Status {
    let Ok(installed) = Version::parse(env!("CARGO_PKG_VERSION")) else {
        return Status::Unavailable;
    };
    let token = github_token();
    let agent = github_agent(Duration::from_secs(8), 0);
    check_releases(
        &agent,
        &release_api_url(),
        platform,
        installed,
        token.as_deref(),
    )
}

fn github_token() -> Option<String> {
    env::var("NOISETRIM_GITHUB_TOKEN")
        .ok()
        .map(|token| token.trim().to_owned())
        .filter(|token| !token.is_empty())
}

fn github_agent(timeout: Duration, redirects: u32) -> ureq::Agent {
    ureq::Agent::config_builder()
        .tls_config(
            TlsConfig::builder()
                .root_certs(RootCerts::PlatformVerifier)
                .build(),
        )
        .https_only(true)
        .max_redirects(redirects)
        .redirect_auth_headers(RedirectAuthHeaders::Never)
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into()
}

fn check_releases(
    agent: &ureq::Agent,
    endpoint: &str,
    platform: Platform,
    mut version: Version,
    token: Option<&str>,
) -> Status {
    let mut latest = None;
    for page in 1.. {
        let mut request = agent
            .get(endpoint)
            .query("per_page", "100")
            .query("page", page.to_string())
            .header("Accept", "application/vnd.github+json")
            .header("User-Agent", USER_AGENT)
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(token) = token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }

        let Ok(mut response) = request.call() else {
            return Status::Unavailable;
        };
        match response.status().as_u16() {
            200 => {}
            429 => return Status::TryLater,
            403 if response.headers().contains_key("Retry-After")
                || response
                    .headers()
                    .get("X-RateLimit-Remaining")
                    .is_some_and(|value| value == "0") =>
            {
                return Status::TryLater;
            }
            401 | 403 | 404 => return Status::AccessRequired,
            _ => return Status::Unavailable,
        }
        let has_next = response
            .headers()
            .get_all("Link")
            .iter()
            .filter_map(|value| value.to_str().ok())
            .flat_map(|value| value.split(','))
            .any(|link| link.trim().ends_with("rel=\"next\""));
        let Ok(releases) = response
            .body_mut()
            .with_config()
            .limit(8 * 1024 * 1024)
            .read_json::<Vec<GitHubRelease>>()
        else {
            return Status::Unavailable;
        };

        if let Some(update) = newest_update(&version, platform, releases) {
            version = update.version.clone();
            latest = Some(update);
        }
        if !has_next {
            break;
        }
    }
    latest.map_or(Status::Current, Status::Available)
}

fn newest_update(
    installed: &Version,
    platform: Platform,
    releases: Vec<GitHubRelease>,
) -> Option<Update> {
    releases
        .into_iter()
        .filter(|release| !release.draft && !release.prerelease)
        .filter_map(|release| {
            let version = platform.version(&release.tag_name)?;
            if !version.cmp_precedence(installed).is_gt() {
                return None;
            }
            let (asset, checksum) =
                platform
                    .asset_suffixes()
                    .iter()
                    .copied()
                    .find_map(|suffix| {
                        release.assets.iter().find_map(|asset| {
                            if !asset.name.to_ascii_lowercase().ends_with(suffix) {
                                return None;
                            }
                            let name = format!("{}.sha256", asset.name);
                            let checksum =
                                release.assets.iter().find(|other| other.name == name)?;
                            Some((asset.clone(), checksum.id))
                        })
                    })?;
            Some(Update {
                version,
                platform,
                asset,
                checksum,
            })
        })
        .max_by(|a, b| a.version.cmp_precedence(&b.version))
}

fn download_github(update: &Update) -> Result<install::Prepared> {
    let token = github_token();
    let agent = github_agent(Duration::from_secs(180), 5);
    let target = env::current_exe().context("Find the installed executable")?;
    let download = download_assets(&agent, &release_api_url(), token.as_deref(), update)?;
    let prepared = install::Prepared::new(target)?;
    prepared.prepare_helper()?;
    stage_download(update, &prepared, download)?;
    Ok(prepared)
}

fn download_assets(
    agent: &ureq::Agent,
    releases_url: &str,
    token: Option<&str>,
    update: &Update,
) -> Result<File> {
    let fetch = |id| {
        let mut request = agent
            .get(format!("{releases_url}/assets/{id}"))
            .header("Accept", "application/octet-stream")
            .header("User-Agent", USER_AGENT)
            .header("X-GitHub-Api-Version", "2022-11-28");
        if let Some(token) = token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        let response = request.call().context("Download from GitHub")?;
        ensure!(
            response.status() == 200,
            "GitHub returned HTTP {}",
            response.status()
        );
        Ok(response)
    };

    let checksum = fetch(update.checksum)?
        .body_mut()
        .with_config()
        .limit(4096)
        .read_to_string()
        .context("Read the release checksum")?;
    let expected = parse_checksum(&checksum, &update.asset.name)?;

    let mut download = tempfile::tempfile()?;
    io::copy(
        &mut fetch(update.asset.id)?
            .body_mut()
            .with_config()
            .limit(MAX_ASSET_BYTES)
            .reader(),
        &mut download,
    )
    .context("Read the release asset")?;
    download.rewind()?;
    ensure!(
        file_digest(&mut download)?.as_ref() == expected,
        "The downloaded file did not match the release checksum"
    );
    download.rewind()?;
    Ok(download)
}

fn stage_download(update: &Update, prepared: &install::Prepared, download: File) -> Result<()> {
    if update.platform == Platform::Windows {
        if update
            .asset
            .name
            .to_ascii_lowercase()
            .ends_with(WINDOWS_ZIP)
        {
            return stage_windows_archive(prepared, download);
        }
        return stage_executable(prepared, download, b"MZ", None);
    }
    #[cfg(target_os = "linux")]
    {
        stage_linux_archive(prepared, download, &update.asset.name)
    }
    #[cfg(not(target_os = "linux"))]
    anyhow::bail!("This release archive requires Linux")
}

fn stage_windows_archive(prepared: &install::Prepared, download: File) -> Result<()> {
    let mut zip = zip::ZipArchive::new(download).context("Open the Windows release ZIP")?;
    let (binary, size) = windows_zip_entry(&mut zip, "noisetrim.exe")?;
    stage_executable(prepared, binary, b"MZ", Some(size))?;
    let mut remaining = MAX_ASSET_BYTES - size;
    let folder = prepared.stage_package()?;
    for &entry in WINDOWS_PACKAGE_FILES {
        let (mut resource, size) = windows_zip_entry(&mut zip, entry)?;
        remaining = remaining
            .checked_sub(size)
            .context("The Windows ZIP is too large")?;
        let mut file = File::create_new(folder.join(entry))?;
        ensure!(
            io::copy(&mut resource, &mut file)? == size,
            "Incomplete ZIP entry {entry}"
        );
        file.sync_all()?;
    }
    Ok(())
}

fn windows_zip_entry<'a>(
    zip: &'a mut zip::ZipArchive<File>,
    name: &str,
) -> Result<(impl Read + 'a, u64)> {
    let entry = zip
        .by_name(name)
        .with_context(|| format!("Find {name} in the ZIP"))?;
    ensure!(
        entry.is_file() && (1..=MAX_ASSET_BYTES).contains(&entry.size()),
        "Invalid ZIP entry {name}"
    );
    let size = entry.size();
    Ok((entry.take(size + 1), size))
}

fn parse_checksum(contents: &str, asset: &str) -> Result<[u8; 32]> {
    let (hex, filename) = contents
        .trim()
        .split_once(char::is_whitespace)
        .context("Invalid release checksum")?;
    ensure!(
        hex.len() == 64 && hex.is_ascii() && filename.trim_start().trim_start_matches('*') == asset,
        "The release checksum does not identify the download"
    );
    let mut expected = [0; 32];
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte =
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).context("Invalid SHA-256 checksum")?;
    }
    Ok(expected)
}

fn file_digest(mut file: impl Read) -> io::Result<digest::Digest> {
    let mut hash = digest::Context::new(&SHA256);
    let mut buffer = [0; 32 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            return Ok(hash.finish());
        }
        hash.update(&buffer[..count]);
    }
}

fn stage_executable(
    prepared: &install::Prepared,
    mut source: impl Read,
    magic: &[u8],
    expected_size: Option<u64>,
) -> Result<()> {
    let mut header = [0; 4];
    let prefix = &mut header[..magic.len()];
    source
        .read_exact(prefix)
        .context("Read the executable header")?;
    ensure!(
        prefix == magic,
        "The release did not contain a compatible executable"
    );
    prepared.stage(io::Cursor::new(prefix).chain(source), expected_size)
}

#[cfg(target_os = "linux")]
fn stage_linux_archive(prepared: &install::Prepared, download: File, asset: &str) -> Result<()> {
    let dirname = asset
        .strip_suffix(".tar.gz")
        .context("Invalid Linux archive name")?;
    let binary = std::path::Path::new(dirname).join("bin/noisetrim");
    let data = flate2::read::GzDecoder::new(download).take(MAX_ASSET_BYTES);
    let mut archive = tar::Archive::new(data);
    for entry in archive.entries()? {
        let entry = entry?;
        if entry.path()?.as_ref() == binary {
            ensure!(
                entry.header().entry_type().is_file(),
                "The archive executable is not a regular file"
            );
            let size = entry.size();
            return stage_executable(prepared, entry, b"\x7fELF", Some(size));
        }
    }
    anyhow::bail!("The Linux release did not contain bin/noisetrim")
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Write},
        net::{TcpListener, TcpStream},
    };

    use super::*;

    fn read_request(listener: &TcpListener) -> (TcpStream, String) {
        let (client, _) = listener.accept().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut reader = BufReader::new(&client);
        let mut request = String::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                return (client, request.to_ascii_lowercase());
            }
            request.push_str(&line);
        }
    }

    fn release(tag: &str, name: &str) -> GitHubRelease {
        GitHubRelease {
            tag_name: tag.into(),
            draft: false,
            prerelease: false,
            assets: vec![
                GitHubAsset {
                    id: 1,
                    name: name.into(),
                },
                GitHubAsset {
                    id: 2,
                    name: format!("{name}.sha256"),
                },
            ],
        }
    }

    fn completed_check() -> Updates {
        let update = newest_update(
            &Version::new(1, 0, 0),
            Platform::Linux,
            vec![release("v1.1.0", "noisetrim-1.1.0-linux-x86_64.tar.gz")],
        )
        .unwrap();
        let mut updates = Updates::new(None);
        let (sender, receiver) = mpsc::channel();
        updates.status = Status::Checking;
        updates.result = Some(receiver);
        updates.next_check = Instant::now() + CHECK_INTERVAL;
        sender
            .send(Completion::Check(Status::Available(update)))
            .unwrap();
        updates
    }

    #[test]
    fn a_verified_download_waits_for_install_or_cancellation() -> Result<()> {
        let folder = tempfile::tempdir()?;
        for cancel in [true, false] {
            let mut updates = completed_check();
            let package = install::Prepared::new(folder.path().join("noisetrim"))?;
            let directory = package.directory().to_owned();
            let (wake, ready) = mpsc::channel();
            updates.poll_with(true, move || wake.send(()).unwrap(), move |_| Ok(package));
            assert!(matches!(updates.status, Status::Downloading(_)));
            ready.recv_timeout(Duration::from_secs(5))?;
            updates.poll(true, || {});
            assert!(matches!(updates.status, Status::Ready { .. }));
            assert!(directory.is_dir());
            updates.next_check = Instant::now();
            assert!(updates.time_until_check().is_none());
            updates.check(|| {});
            assert!(matches!(updates.status, Status::Ready { .. }));
            if cancel {
                updates.cancel_download();
                assert!(updates.error.is_none());
            } else {
                // This empty staging folder has no helper. Remain open for retry.
                assert!(!updates.install(true));
                assert!(updates.error.is_some());
            }
            assert!(!directory.exists());
            updates.poll(true, || {});
            assert!(matches!(updates.status, Status::Available(_)));
            assert!(updates.result.is_none());
            assert!(updates.time_until_check().unwrap() > CHECK_INTERVAL / 2);
        }
        Ok(())
    }

    #[test]
    fn disabling_updates_discards_a_late_download() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let package = install::Prepared::new(folder.path().join("noisetrim"))?;
        let directory = package.directory().to_owned();
        let mut updates = completed_check();
        updates.poll(false, || {});
        assert!(matches!(updates.status, Status::Available(_)));
        assert!(updates.result.is_none());
        let (resume, paused) = mpsc::channel();
        let (wake, done) = mpsc::channel();
        updates.download_with(
            move || wake.send(()).unwrap(),
            move |_| {
                paused.recv_timeout(Duration::from_secs(5))?;
                Ok(package)
            },
        );
        assert!(matches!(updates.status, Status::Downloading(_)));
        updates.cancel_download();
        resume.send(())?;
        done.recv_timeout(Duration::from_secs(5))?;
        updates.poll(false, || {});
        assert!(matches!(updates.status, Status::Available(_)));
        assert!(!directory.exists());
        Ok(())
    }

    #[test]
    fn a_failed_replacement_does_not_restart_the_update_loop() {
        if Platform::current().is_some() {
            assert_eq!(Updates::new(None).time_until_check(), Some(Duration::ZERO));
            let failed = Updates::new(Some("Replacement failed".into()));
            assert!(failed.time_until_check().unwrap() > CHECK_INTERVAL / 2);
            assert!(failed.error.is_some());
        }
    }

    #[test]
    fn selects_highest_stable_release_compatible_with_platform() {
        let linux = "noisetrim-0.10.0-linux-x86_64.tar.gz";
        let windows = "NoiseTrim-0.11.0-windows-x64.exe";
        let releases = vec![
            GitHubRelease {
                draft: true,
                ..release("linux-v4.0.0", linux)
            },
            GitHubRelease {
                prerelease: true,
                ..release("linux-v3.0.0", linux)
            },
            release("linux-v2.0.0-rc.1", linux),
            release("windows-v1.2.0", windows),
            release("v1.1.0", "noisetrim-linux-aarch64.tar.gz"),
            GitHubRelease {
                assets: vec![GitHubAsset {
                    id: 1,
                    name: linux.into(),
                }],
                ..release("v1.0.0", linux)
            },
            release("linux-v0.10.0", linux),
            release("v0.9.9", linux),
        ];
        let installed = Version::parse("0.2.0").unwrap();
        let update = newest_update(&installed, Platform::Linux, releases).unwrap();
        assert_eq!(update.version, Version::parse("0.10.0").unwrap());
        assert_eq!(update.asset.name, linux);
        assert_eq!(update.checksum, 2);
        assert!(
            newest_update(
                &installed,
                Platform::Windows,
                vec![
                    release("linux-v3.0.0", windows),
                    release("windows-v0.2.0", windows),
                    release("windows-v0.1.0", windows),
                    release("v9.0.0", "noisetrim-9.0.0-windows-x64.msi"),
                ]
            )
            .is_none()
        );
        assert!(
            newest_update(
                &installed,
                Platform::Windows,
                vec![release("windows-v0.11.0", windows),]
            )
            .is_some()
        );
    }

    #[test]
    fn portable_updates_skip_the_old_windows_resource_layout() {
        let current = Version::new(1, 4, 1);
        let legacy = "noisetrim-1.4.2-upgrade-windows-x64.zip";
        let portable = "noisetrim-1.4.2-windows-x64-portable.zip";
        assert!(
            newest_update(&current, Platform::Windows, vec![release("v1.4.2", legacy)]).is_none()
        );
        let mut both = release("v1.4.2", legacy);
        both.assets.extend(release("v1.4.2", portable).assets);
        let update = newest_update(&current, Platform::Windows, vec![both]).unwrap();
        assert_eq!(update.asset.name, portable);
    }

    #[test]
    fn prefers_a_windows_zip_with_a_matching_checksum() {
        let exe = "NoiseTrim-0.2.0-windows-x64.exe";
        let zip = "NoiseTrim-0.2.0-windows-x64-portable.zip";
        let mut both = release("v0.2.0", exe);
        both.assets.extend(release("v0.2.0", zip).assets);
        let select = |release| {
            newest_update(&Version::new(0, 1, 0), Platform::Windows, vec![release])
                .unwrap()
                .asset
                .name
        };
        assert_eq!(select(both), zip);
        let mut missing_checksum = release("v0.2.0", exe);
        missing_checksum
            .assets
            .push(release("v0.2.0", zip).assets.remove(0));
        assert_eq!(select(missing_checksum), exe);
    }

    #[test]
    fn checks_all_release_pages_and_sends_authentication() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/releases", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            for page in 1..=2 {
                let (mut client, request) = read_request(&listener);
                assert!(request.contains(&format!("page={page} http")));
                assert!(request.contains("authorization: bearer test-token"));
                let (link, body) = if page == 1 {
                    (
                        "Link: <https://api.github.com/another-page>; rel=\"next\"\r\n",
                        "[]",
                    )
                } else {
                    (
                        "",
                        r#"[{"tag_name":"linux-v0.2.0","draft":false,"prerelease":false,"assets":[{"id":7,"name":"noisetrim-0.2.0-linux-x86_64.tar.gz"},{"id":8,"name":"noisetrim-0.2.0-linux-x86_64.tar.gz.sha256"}]}]"#,
                    )
                };
                write!(client, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{link}\r\n{body}", body.len()).unwrap();
            }
        });
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(3)))
            .build()
            .into();
        let status = check_releases(
            &agent,
            &url,
            Platform::Linux,
            Version::new(0, 1, 0),
            Some("test-token"),
        );
        assert!(
            matches!(status, Status::Available(update) if update.version == Version::new(0, 2, 0))
        );
        server.join().unwrap();
    }

    #[test]
    fn stages_and_swaps_the_verified_windows_package_without_touching_settings() {
        let name = "noisetrim-0.2.0-windows-x64-portable.zip";
        let executable = b"MZfixture";
        let mut zip = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        zip.start_file("noisetrim.exe", options).unwrap();
        zip.write_all(executable).unwrap();
        for &entry in WINDOWS_PACKAGE_FILES {
            zip.start_file(entry, options).unwrap();
            zip.write_all(entry.as_bytes()).unwrap();
        }
        zip.start_file("noisetrim.ron", options).unwrap();
        zip.write_all(b"packaged settings").unwrap();
        let zip = zip.finish().unwrap().into_inner();
        let hex: String = digest::digest(&SHA256, &zip)
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let checksum = format!("{hex}  {name}\n");
        let update = newest_update(
            &Version::new(0, 1, 0),
            Platform::Windows,
            vec![release("v0.2.0", name)],
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("NoiseTrim.exe");
        let settings = dir.path().join("noisetrim.ron");
        let old_model = dir.path().join("resources/dpdfnet.onnx");
        let obsolete = dir.path().join("resources/localvqe-weights.f32");
        let licenses = dir.path().join("LICENSES.txt");
        std::fs::write(&target, b"old executable").unwrap();
        std::fs::write(&settings, b"personal settings").unwrap();
        std::fs::create_dir_all(old_model.parent().unwrap()).unwrap();
        std::fs::write(&old_model, b"old model").unwrap();
        std::fs::write(&obsolete, b"old echo model").unwrap();
        std::fs::write(&licenses, b"old licenses").unwrap();

        for (data, verified, fail_restart) in [
            (b"wrong archive".to_vec(), false, false),
            (zip.clone(), true, true),
            (zip, true, false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}/releases", listener.local_addr().unwrap());
            let checksum = checksum.clone();
            let server = thread::spawn(move || {
                for (path, body) in [
                    ("/releases/assets/2", Some(checksum.as_bytes())),
                    ("/releases/assets/1", None),
                    ("/download", Some(data.as_slice())),
                ] {
                    let (mut client, request) = read_request(&listener);
                    assert!(request.starts_with(&format!("get {path} ")));
                    assert_eq!(
                        request.contains("authorization: bearer test-token"),
                        path != "/download"
                    );
                    assert!(request.contains("accept: application/octet-stream"));
                    let Some(body) = body else {
                        client.write_all(b"HTTP/1.1 302 Found\r\nConnection: close\r\nLocation: /download\r\nContent-Length: 0\r\n\r\n").unwrap();
                        continue;
                    };
                    write!(
                        client,
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    client.write_all(body).unwrap();
                }
            });
            let agent = ureq::Agent::config_builder()
                .proxy(None)
                .max_redirects(1)
                .redirect_auth_headers(RedirectAuthHeaders::Never)
                .timeout_global(Some(Duration::from_secs(3)))
                .build()
                .into();
            let prepared = install::Prepared::new(target.clone()).unwrap();
            let result = download_assets(&agent, &endpoint, Some("test-token"), &update)
                .and_then(|download| stage_download(&update, &prepared, download));
            let staged = prepared.directory().join("replacement");
            assert_eq!(std::fs::read(&target).unwrap(), b"old executable");
            assert_eq!(std::fs::read(&old_model).unwrap(), b"old model");
            assert_eq!(std::fs::read(&licenses).unwrap(), b"old licenses");
            if verified {
                result.unwrap();
                assert_eq!(std::fs::read(staged).unwrap(), executable);
                let result = install::install_package(prepared.directory(), &target, || {
                    assert_eq!(std::fs::read(&target)?, executable);
                    assert!(!obsolete.exists());
                    assert!(dir.path().join("resources/echo-weights.f32").is_file());
                    for &entry in WINDOWS_PACKAGE_FILES {
                        assert_eq!(std::fs::read(dir.path().join(entry))?, entry.as_bytes());
                    }
                    if fail_restart {
                        return Err(io::Error::other("test restart failure"));
                    }
                    Ok(())
                });
                if fail_restart {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("Start the updated app")
                    );
                    assert_eq!(std::fs::read(&target).unwrap(), b"old executable");
                    assert_eq!(std::fs::read(&old_model).unwrap(), b"old model");
                    assert_eq!(std::fs::read(&obsolete).unwrap(), b"old echo model");
                    assert_eq!(std::fs::read(&licenses).unwrap(), b"old licenses");
                } else {
                    result.unwrap();
                    assert_eq!(std::fs::read(&target).unwrap(), executable);
                    assert_eq!(
                        std::fs::read_dir(dir.path().join("resources"))
                            .unwrap()
                            .count(),
                        3
                    );
                }
            } else {
                assert!(result.unwrap_err().to_string().contains("checksum"));
                assert!(!staged.exists());
                assert!(!prepared.directory().join(install::PACKAGE).exists());
            }
            assert_eq!(std::fs::read(&settings).unwrap(), b"personal settings");
            server.join().unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn extracts_the_linux_executable_and_keeps_its_mode() {
        use flate2::{Compression, write::GzEncoder};
        use std::{fs, os::unix::fs::PermissionsExt};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("noisetrim");
        fs::write(&target, b"old executable").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o751)).unwrap();
        let prepared = install::Prepared::new(target).unwrap();

        let mut package = tempfile::tempfile().unwrap();
        let mut archive = tar::Builder::new(GzEncoder::new(&mut package, Compression::fast()));
        for (filename, body) in [
            (
                "noisetrim-1-linux-x86_64/share/noisetrim.desktop",
                &b"desktop"[..],
            ),
            (
                "noisetrim-1-linux-x86_64/bin/noisetrim",
                &b"\x7fELFfixture"[..],
            ),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            header.set_size(body.len() as u64);
            archive.append_data(&mut header, filename, body).unwrap();
        }
        archive.into_inner().unwrap().finish().unwrap();
        package.rewind().unwrap();
        stage_linux_archive(&prepared, package, "noisetrim-1-linux-x86_64.tar.gz").unwrap();
        let staged = prepared.directory().join("replacement");
        assert_eq!(fs::read(&staged).unwrap(), b"\x7fELFfixture");
        assert_eq!(
            fs::metadata(staged).unwrap().permissions().mode() & 0o777,
            0o751
        );
        assert_eq!(fs::read_dir(prepared.directory()).unwrap().count(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn refuses_an_incomplete_linux_executable() -> Result<()> {
        use flate2::{Compression, write::GzEncoder};

        let dir = tempfile::tempdir()?;
        let target = dir.path().join("noisetrim");
        std::fs::write(&target, b"old executable")?;
        let prepared = install::Prepared::new(target.clone())?;
        let mut package = tempfile::tempfile()?;
        let mut compressed = GzEncoder::new(&mut package, Compression::fast());
        let mut header = tar::Header::new_gnu();
        header.set_path("noisetrim-1-linux-x86_64/bin/noisetrim")?;
        header.set_mode(0o755);
        header.set_size(512);
        header.set_cksum();
        compressed.write_all(header.as_bytes())?;
        compressed.write_all(b"\x7fELFpartial")?;
        compressed.finish()?;
        package.rewind()?;

        let error =
            stage_linux_archive(&prepared, package, "noisetrim-1-linux-x86_64.tar.gz").unwrap_err();
        assert!(error.to_string().contains("incomplete"));
        assert_eq!(std::fs::read(target)?, b"old executable");
        Ok(())
    }
}
