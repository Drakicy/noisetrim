#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod gui;
mod reopen;
mod startup;
mod tray;
mod updates;

use std::{
    fs::{self, File, TryLockError},
    io,
    path::Path,
    sync::Arc,
};

use anyhow::Context;
use eframe::{egui, icon_data};
use gui::NoiseTrim;

const APP_NAME: &str = "NoiseTrim";
const APP_ID: &str = "noisetrim";
const WINDOW_WIDTH: f32 = 784.0;
const WINDOW_HEIGHT: f32 = 500.0;

fn main() -> eframe::Result<()> {
    if updates::handle_startup().map_err(|error| eframe::Error::AppCreation(error.into()))? {
        return Ok(());
    }

    #[cfg(target_os = "linux")]
    if let Err(error) = noisetrim::audio::prepare_pulse_client() {
        eprintln!("Prepare the local audio server connection: {error:#}");
    }

    let data_dir = eframe::storage_dir(APP_ID)
        .context("Find the NoiseTrim data folder")
        .map_err(|error| eframe::Error::AppCreation(error.into()))?;
    let lock = claim_instance(&data_dir)
        .context("Claim the NoiseTrim instance lock")
        .map_err(|error| eframe::Error::AppCreation(error.into()))?;
    let start_in_tray = std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == startup::TRAY_ARG);
    let Some(_instance) = lock else {
        if !start_in_tray {
            let _ = reopen::show_existing(&data_dir);
        }
        return Ok(());
    };
    #[cfg(noisetrim_external_models)]
    if let Err(error) = noisetrim::dsp::prepare_model_resources() {
        eprintln!("Prepare echo model: {error:#}");
    }
    let reopen = match reopen::Reopen::publish(&data_dir) {
        Ok(reopen) => Some(reopen),
        Err(error) => {
            eprintln!("Prepare window activation: {error:#}");
            None
        }
    };
    if let Err(error) = startup::migrate() {
        eprintln!("Update the login startup command: {error:#}");
    }

    #[cfg(target_os = "windows")]
    let persistence_path = Some(
        std::env::current_exe()
            .and_then(|executable| windows_settings_path(&executable))
            .context("Find noisetrim.ron beside the Windows executable")
            .map_err(|error| eframe::Error::AppCreation(error.into()))?,
    );
    #[cfg(not(target_os = "windows"))]
    let persistence_path = eframe::storage_dir("mic-cleaner").and_then(|previous_dir| {
        let error = migrate_settings(&previous_dir, &data_dir).err()?;
        eprintln!("Migrate Mic Cleaner preferences: {error:#}");
        let previous_settings = previous_dir.join("app.ron");
        previous_settings.is_file().then_some(previous_settings)
    });
    let icon = Arc::new(
        icon_data::from_png_bytes(include_bytes!("../assets/noisetrim.png"))
            .expect("Decode the bundled NoiseTrim icon"),
    );

    eframe::run_native(
        APP_NAME,
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_app_id(APP_ID)
                .with_icon(Arc::clone(&icon))
                .with_active(!start_in_tray)
                .with_inner_size([WINDOW_WIDTH, WINDOW_HEIGHT])
                .with_resizable(false)
                .with_maximize_button(false),
            #[cfg(target_os = "linux")]
            event_loop_builder: Some(Box::new(tray::enable_window_hiding)),
            persistence_path,
            persist_window: false,
            ..Default::default()
        },
        Box::new(move |cc| Ok(Box::new(NoiseTrim::new(cc, &icon, start_in_tray, reopen)))),
    )
}

#[cfg(any(target_os = "windows", test))]
fn windows_settings_path(executable: &Path) -> io::Result<std::path::PathBuf> {
    Ok(executable
        .parent()
        .ok_or_else(|| io::Error::other("Cannot find the executable folder"))?
        .join("noisetrim.ron"))
}

#[cfg(not(target_os = "windows"))]
fn migrate_settings(previous_dir: &Path, data_dir: &Path) -> io::Result<()> {
    let destination = data_dir.join("app.ron");
    if destination.try_exists()? {
        return Ok(());
    }
    let mut previous = match File::open(previous_dir.join("app.ron")) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let mut settings = tempfile::NamedTempFile::new_in(data_dir)?;
    io::copy(&mut previous, &mut settings)?;
    match settings.persist_noclobber(destination) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.error),
    }
}

fn claim_instance(data_dir: &Path) -> io::Result<Option<File>> {
    fs::create_dir_all(data_dir)?;
    // Keep the lock file in place so every launch opens the same file.
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(data_dir.join("instance.lock"))?;
    match lock.try_lock() {
        Ok(()) => Ok(Some(lock)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_instance_can_start_only_after_the_first_releases_the_lock() -> io::Result<()> {
        let directory = tempfile::tempdir()?;
        let held = claim_instance(directory.path())?.expect("First instance should start");
        assert!(claim_instance(directory.path())?.is_none());
        drop(held);
        assert!(claim_instance(directory.path())?.is_some());
        Ok(())
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn migration_copies_legacy_settings_once() -> io::Result<()> {
        let previous = tempfile::tempdir()?;
        let current = tempfile::tempdir()?;
        migrate_settings(previous.path(), current.path())?;
        let source = previous.path().join("app.ron");
        let destination = current.path().join("app.ron");
        assert!(!destination.exists());
        fs::write(&source, "legacy settings")?;
        migrate_settings(previous.path(), current.path())?;
        assert_eq!(fs::read_to_string(&destination)?, "legacy settings");
        fs::write(&destination, "updated settings")?;
        migrate_settings(previous.path(), current.path())?;
        assert_eq!(fs::read_to_string(&destination)?, "updated settings");
        assert_eq!(fs::read_to_string(&source)?, "legacy settings");
        Ok(())
    }

    #[test]
    fn windows_settings_are_local_to_each_executable_folder() -> io::Result<()> {
        let portable = tempfile::tempdir()?;
        let second = tempfile::tempdir()?;
        let first = windows_settings_path(&portable.path().join("noisetrim.exe"))?;
        let other = windows_settings_path(&second.path().join("noisetrim.exe"))?;
        assert_eq!(first, portable.path().join("noisetrim.ron"));
        assert_eq!(other, second.path().join("noisetrim.ron"));
        fs::write(&first, "portable settings")?;
        assert!(!other.exists());
        Ok(())
    }
}
