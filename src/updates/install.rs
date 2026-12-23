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
use crate::startup;

const STAGING_PREFIX: &str = ".noisetrim-update-";
const HELPER: &str = if cfg!(windows) {
    "helper.exe"
} else {
    "helper"
};
const REPLACEMENT: &str = "replacement";
pub(super) const PACKAGE: &str = "package";
const RESOURCES: &str = "resources";
const LICENSES: &str = "LICENSES.txt";
const PREVIOUS: &str = "previous";
const APPLY: &str = "--apply-noisetrim-update";
const CLEANUP: &str = "--finish-noisetrim-update";
pub(super) const ERROR_ENV: &str = "NOISETRIM_UPDATE_ERROR";

// Keep the helper's pipe open until the OS tears down this process.
static HANDOFF: OnceLock<ChildStdin> = OnceLock::new();

#[derive(Debug)]
pub(crate) struct Prepared {
    directory: TempDir,
    target: PathBuf,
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
        Ok(Self { directory, target })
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

    pub(super) fn stage_package(&self) -> Result<PathBuf> {
        let directory = self.directory().join(PACKAGE);
        fs::create_dir_all(directory.join(RESOURCES))?;
        Ok(directory)
    }

    pub(super) fn start(self, in_tray: bool) -> Result<()> {
        ensure!(
            HANDOFF.get().is_none(),
            "An update is already restarting NoiseTrim"
        );
        let helper = self.directory().join(HELPER);
        let mut child = Command::new(helper)
            .arg(APPLY)
            .arg(&self.target)
            .args(in_tray.then_some(startup::TRAY_ARG))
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
        if directory.join(PACKAGE).try_exists()? {
            let instance =
                crate::claim_instance(&lock_dir)?.context("NoiseTrim is already running")?;
            return install_package(directory, target, || {
                drop(instance);
                launch(target, directory, None)
            });
        }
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

// Flat resource paths are shared by both executables. Swap the package only
// after the previous instance exits, and restore the whole set on failure.
pub(super) fn install_package(
    directory: &Path,
    target: &Path,
    restart: impl FnOnce() -> io::Result<()>,
) -> Result<()> {
    let dest = target.parent().context("Find the installation folder")?;
    let package = directory.join(PACKAGE);
    let backup = directory.join(PREVIOUS);
    fs::create_dir(&backup)?;
    let mut files = [
        (
            package.join(RESOURCES),
            dest.join(RESOURCES),
            RESOURCES,
            false,
        ),
        (package.join(LICENSES), dest.join(LICENSES), LICENSES, true),
        (
            directory.join(REPLACEMENT),
            target.to_owned(),
            REPLACEMENT,
            true,
        ),
    ]
    .map(
        |(incoming, installed, name, replace_in_place)| PackageFile {
            incoming,
            installed,
            backup: backup.join(name),
            replace_in_place,
            moved_previous: false,
            installed_new: false,
        },
    );

    let result = (|| -> Result<()> {
        for file in &mut files {
            file.install()
                .with_context(|| format!("Install {}", file.installed.display()))?;
        }
        restart().context("Start the updated app")
    })();

    if let Err(error) = result {
        let mut recovery_error = None;
        for file in files.iter().rev() {
            if let Err(recovery) = file.restore() {
                recovery_error.get_or_insert(recovery);
            }
        }
        if let Some(recovery) = recovery_error {
            return Err(error.context(format!(
                "Could not restore the previous package ({recovery}). Backup: {}",
                backup.display()
            )));
        }
        return Err(error);
    }

    let _ = fs::remove_dir_all(backup);
    Ok(())
}

struct PackageFile {
    incoming: PathBuf,
    installed: PathBuf,
    backup: PathBuf,
    replace_in_place: bool,
    moved_previous: bool,
    installed_new: bool,
}

impl PackageFile {
    fn install(&mut self) -> io::Result<()> {
        if self.installed.try_exists()? {
            if self.replace_in_place {
                fs::copy(&self.installed, &self.backup)?;
            } else {
                replace(&self.installed, &self.backup)?;
            }
            self.moved_previous = true;
        }
        replace(&self.incoming, &self.installed)?;
        self.installed_new = true;
        Ok(())
    }

    fn restore(&self) -> io::Result<()> {
        if self.replace_in_place && self.moved_previous {
            return if self.installed_new {
                replace(&self.backup, &self.installed)
            } else {
                fs::remove_file(&self.backup)
            };
        }
        if self.installed_new {
            replace(&self.installed, &self.incoming)?;
        }
        if self.moved_previous {
            replace(&self.backup, &self.installed)?;
        }
        Ok(())
    }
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
    command
        .arg(CLEANUP)
        .arg(directory)
        .args(startup::tray_requested().then_some(startup::TRAY_ARG))
        .env_remove(ERROR_ENV);
    if let Some(error) = error {
        command.env(ERROR_ENV, error);
    }
    command.spawn()?;
    Ok(())
}

fn clean_up(directory: &Path) {
    for _ in 0..30 {
        // An incomplete rollback leaves its backup available for recovery.
        match fs::remove_dir(directory.join(PREVIOUS)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => {
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        }
        let _ = fs::remove_dir_all(directory.join(PACKAGE));
        let _ = fs::remove_file(directory.join(REPLACEMENT));
        let _ = fs::remove_file(directory.join(HELPER));
        match fs::remove_dir(directory) {
            Ok(()) => return,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return,
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_file_swap_restores_the_original_package() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let target = directory.path().join("noisetrim.exe");
        let model = directory.path().join(RESOURCES).join("dpdfnet.onnx");
        let licenses = directory.path().join(LICENSES);
        fs::create_dir(model.parent().unwrap())?;
        fs::write(&target, b"old executable")?;
        fs::write(&model, b"old model")?;
        fs::write(&licenses, b"old licenses")?;

        let prepared = Prepared::new(target.clone())?;
        let package = prepared.stage_package()?;
        fs::write(package.join(RESOURCES).join("dpdfnet.onnx"), b"new model")?;
        // A missing staged license makes installation fail after moving the models.
        install_package(prepared.directory(), &target, || panic!("restart called"))
            .expect_err("the package is incomplete");

        assert_eq!(fs::read(target)?, b"old executable");
        assert_eq!(fs::read(model)?, b"old model");
        assert_eq!(fs::read(licenses)?, b"old licenses");
        Ok(())
    }
}
