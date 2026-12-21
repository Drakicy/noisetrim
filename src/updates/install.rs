use std::{
    env, fs,
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{ChildStdin, Command, Stdio},
    sync::OnceLock,
    thread,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use tempfile::TempDir;

use super::file_digest;

const STAGING_PREFIX: &str = ".noisetrim-update-";
const HELPER: &str = if cfg!(windows) {
    "helper.exe"
} else {
    "helper"
};
const REPLACEMENT: &str = "replacement";
const RESOURCES: &str = "resources";
const APPLY: &str = "--apply-noisetrim-update";
const CLEANUP: &str = "--finish-noisetrim-update";
pub(super) const ERROR_ENV: &str = "NOISETRIM_UPDATE_ERROR";

// Keep the helper's pipe open until the OS tears down this process.
static HANDOFF: OnceLock<ChildStdin> = OnceLock::new();

pub(super) struct Prepared {
    directory: TempDir,
    target: PathBuf,
    resource_version: Option<semver::Version>,
}

impl Prepared {
    pub(super) fn new(target: PathBuf) -> Result<Self> {
        let parent = target.parent().context("Find the installation folder")?;
        let mut builder = tempfile::Builder::new();
        builder.prefix(STAGING_PREFIX);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let directory = builder.tempdir_in(parent).with_context(|| {
            format!(
                "Cannot write to the installation folder {}",
                parent.display()
            )
        })?;
        Ok(Self {
            directory,
            target,
            resource_version: None,
        })
    }

    pub(super) fn directory(&self) -> &Path {
        self.directory.path()
    }

    pub(super) fn stage(
        &self,
        mut source: impl io::Read,
        expected_size: Option<u64>,
    ) -> Result<()> {
        let path = self.directory().join(REPLACEMENT);
        let mut file = File::create_new(&path)?;
        let copied = io::copy(&mut source, &mut file)?;
        ensure!(
            expected_size.is_none_or(|size| copied == size),
            "The release executable was incomplete"
        );
        #[cfg(unix)]
        file.set_permissions(fs::metadata(&self.target)?.permissions())?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    }

    pub(super) fn prepare_helper(&self) -> Result<()> {
        fs::copy(&self.target, self.directory().join(HELPER))
            .context("Prepare the update helper")?;
        Ok(())
    }

    pub(super) fn stage_resources(&mut self, version: &semver::Version) -> Result<PathBuf> {
        let directory = self.directory().join(RESOURCES);
        fs::create_dir(&directory)?;
        self.resource_version = Some(version.clone());
        Ok(directory)
    }

    pub(super) fn publish_resources(&self) -> Result<()> {
        let Some(version) = &self.resource_version else {
            return Ok(());
        };
        let directory = self.directory().join(RESOURCES);
        let destination = self
            .target
            .parent()
            .context("Find the installation folder")?
            .join(RESOURCES)
            .join(version.to_string());
        fs::create_dir_all(&destination)?;
        // The running executable still uses its own version's directory.
        // Install every new resource before starting the executable handoff.
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            replace(&entry.path(), &destination.join(entry.file_name()))
                .context("Install the new NoiseTrim resources")?;
        }
        fs::remove_dir(directory)?;
        Ok(())
    }

    pub(super) fn start(self) -> Result<()> {
        ensure!(
            HANDOFF.get().is_none(),
            "An update is already restarting NoiseTrim"
        );
        let helper = self.directory().join(HELPER);
        let mut child = Command::new(helper)
            .arg(APPLY)
            .arg(&self.target)
            .stdin(Stdio::piped())
            .spawn()
            .context("Start the update helper")?;
        let pipe = child
            .stdin
            .take()
            .expect("The update helper has piped stdin");
        HANDOFF
            .set(pipe)
            .expect("Only the UI thread starts an update");
        let _ = self.directory.keep();
        Ok(())
    }
}

pub(crate) fn handle_startup() -> Result<bool> {
    let mut args = env::args_os().skip(1);
    let Some(action) = args.next() else {
        return Ok(false);
    };
    if action == APPLY {
        let target = PathBuf::from(args.next().context("Find the update target")?);
        let helper = env::current_exe()?;
        let directory = helper.parent().context("Find the update staging folder")?;
        ensure!(
            helper.file_name().is_some_and(|name| name == HELPER)
                && is_staging_for(directory, &target),
            "Invalid update staging folder"
        );
        io::copy(&mut io::stdin().lock(), &mut io::sink())?;
        apply(&helper, &target)?;
        return Ok(true);
    }
    if action == CLEANUP
        && let Some(directory) = args.next().map(PathBuf::from)
        && is_staging_for(&directory, &env::current_exe()?)
    {
        thread::spawn(move || clean_up(&directory));
    }
    Ok(false)
}

fn is_staging_for(directory: &Path, target: &Path) -> bool {
    target.is_absolute()
        && directory.parent() == target.parent()
        && directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(STAGING_PREFIX))
}

fn apply(helper: &Path, target: &Path) -> Result<()> {
    let directory = helper.parent().context("Find the update staging folder")?;
    let replacement = directory.join(REPLACEMENT);
    let lock_dir = eframe::storage_dir(crate::APP_ID).context("Find the app data folder")?;
    let result = (|| -> Result<()> {
        fs::create_dir_all(&lock_dir)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_dir.join("update.lock"))?;
        lock.lock()?;
        verify_target(helper, target)?;
        replace(&replacement, target).context("Replace the installed executable")?;
        if let Err(error) = launch(target, directory, None) {
            fs::copy(helper, &replacement).context("Stage the previous executable")?;
            replace(&replacement, target).context("Restore the previous executable")?;
            return Err(error).context("Start the updated app");
        }
        Ok(())
    })();
    if let Err(error) = result {
        launch(target, directory, Some(&format!("{error:#}"))).with_context(|| {
            format!("Update failed ({error:#}) and NoiseTrim could not restart")
        })?;
    }
    Ok(())
}

fn verify_target(helper: &Path, target: &Path) -> Result<()> {
    ensure!(
        file_digest(File::open(target)?)?.as_ref() == file_digest(File::open(helper)?)?.as_ref(),
        "The installed executable changed while the update was downloading"
    );
    Ok(())
}

fn replace(source: &Path, target: &Path) -> io::Result<()> {
    // Windows may still have the image mapped for a moment after closing the pipe.
    for _ in 0..20 {
        match fs::rename(source, target) {
            Err(error) if cfg!(windows) && matches!(error.raw_os_error(), Some(5 | 32 | 33)) => {
                thread::sleep(Duration::from_millis(100));
            }
            result => return result,
        }
    }
    fs::rename(source, target)
}

fn launch(target: &Path, directory: &Path, error: Option<&str>) -> io::Result<()> {
    let mut command = Command::new(target);
    command.arg(CLEANUP).arg(directory).env_remove(ERROR_ENV);
    if let Some(error) = error {
        command.env(ERROR_ENV, error);
    }
    command.spawn()?;
    Ok(())
}

fn clean_up(directory: &Path) {
    for _ in 0..30 {
        let _ = fs::remove_file(directory.join(REPLACEMENT));
        let _ = fs::remove_file(directory.join(HELPER));
        match fs::remove_dir(directory) {
            Ok(()) => return,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return,
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
}
