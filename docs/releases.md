# Releases

Set the version in `Cargo.toml` and `Cargo.lock`, then run **Release NoiseTrim** from `main`. The workflow tests and packages Linux and Windows in parallel from the same commit. It verifies both checksums before attaching the two packages and their checksums to a shared `v<version>` draft. Enable **Publish after both packages pass verification** to publish in the same run, or leave it off to review the draft first. You can provide release notes when starting the run.

## Linux x86-64

The package targets glibc 2.39 or newer, such as Ubuntu 24.04 or Debian 13. It needs a Linux desktop with OpenGL, ALSA, and PulseAudio or the PulseAudio compatibility service from PipeWire. NoiseTrim creates its own virtual microphone in PipeWire or through PulseAudio.

Download the archive and checksum from the corresponding GitHub release. Run these commands in the directory containing both downloads.

```bash
sha256sum -c noisetrim-1.6.0-linux-x86_64.tar.gz.sha256
tar -xzf noisetrim-1.6.0-linux-x86_64.tar.gz
mkdir -p "$HOME/.local"
cp -a noisetrim-1.6.0-linux-x86_64/. "$HOME/.local/"
"$HOME/.local/bin/noisetrim"
```

The application-menu entry runs `noisetrim` from `PATH`. Include `~/.local/bin` in your desktop session’s `PATH` when using that entry.

To prepare the files locally, build and test on Ubuntu 24.04 with the Rust version in the [build workflow](../.github/workflows/ci.yml). Install a C compiler with GNU C11 support, `libasound2-dev`, `libpipewire-0.3-dev`, `pkg-config`, and [cargo-about 0.9.3](https://github.com/EmbarkStudios/cargo-about/releases/tag/0.9.3) on the build machine. Run from the repository root.

```bash
cargo fetch --locked
cargo test --release --locked
cargo build --release --locked
scripts/package-linux.sh
```

Upload the archive and its `.sha256` file from `dist/` to the shared draft. Test on a desktop with a second app using **NoiseTrim Microphone**. Preserve the `-linux-x86_64.tar.gz` suffix so NoiseTrim can find the download.

## Windows x64

Extract the ZIP ending in `-windows-x64-portable.zip` into a writable folder and run `noisetrim.exe`. It targets x64 Windows 10 build 19041 and later, including Windows 11. Keep `resources` with the executable. NoiseTrim saves your settings in `noisetrim.ron` next to the executable and uses defaults on a fresh extraction. If the executable's path changes, turn **Start with the system** off and on to register the new path. To route audio into other apps, choose a virtual audio cable's playback device in NoiseTrim.

The release workflow runs the Windows test suite from the extracted ZIP. For a live routing check, choose a virtual audio cable's playback device in NoiseTrim and record from the paired recording device. Keep the `-windows-x64-portable.zip` suffix so NoiseTrim 1.4.1 and later recognize the new layout.

To build locally, use an x64 Developer PowerShell with the Windows SDK, Rust with the `x86_64-pc-windows-msvc` target, and `cargo-about` 0.9.3 installed with the `cli` feature. The ZIP in `dist` contains `noisetrim.exe`, `LICENSES.txt`, and the three model files at fixed paths under `resources`. The executable statically links the C runtime.

```powershell
windows/build-portable.ps1
```

## GitHub access and updates

The build workflows use GitHub-hosted runners and GitHub’s built-in workflow token. GitHub Actions sets `GITHUB_REPOSITORY` to the repository that builds the app. NoiseTrim uses that repository for update checks and downloads. For local builds it defaults to `Drakicy/NoiseTrim`. Set `GITHUB_REPOSITORY` to `OWNER/REPOSITORY` before building locally for a different repository.

To upgrade from 1.4.1, use **Check now** and **Update now** once when you have finished recording. Starting in 1.5.0, **Update automatically** uses your existing preference. If you disabled automatic checks, updates remain manual. In 1.6.0 and later, look beside **Check now** for the installed version. You can also hover over **Update automatically** while a download or error message is showing.

NoiseTrim checks at launch and every 24 hours while running. It downloads the newest compatible stable release, verifies its SHA-256 checksum and prepares the files in the installation folder. This requires write access. Both automatic and manual updates restart immediately when the app is **Off** or **Waiting for listener**. If audio is active, NoiseTrim waits for it to stop and checks the listener again before restarting. A hidden app returns to the tray. **Cancel** discards a queued update. A fully closed app checks next time you open it.

Publish the release archive and the matching `.sha256` asset together for each platform. Windows updates replace the executable and its resources after the previous instance exits. The settings file stays in the installation folder. Install the first ZIP with the flat `resources` layout manually if upgrading from a standalone executable or v1.3.0. For Linux, keep the archive layout produced by `scripts/package-linux.sh` so the app can extract `bin/noisetrim`. If releases move to a new GitHub repository, install a build from that repository manually once to switch future update checks to it.

### Windows model files

Keep the three files in `resources` next to `noisetrim.exe`. The app checks the model data before using it.

| File | Purpose |
| --- | --- |
| `echo-weights.f32` | [NoiseTrim echo model](../src/dsp/echo/SOURCE.md) for 48 kHz echo cancellation |
| `dpdfnet-weights.f32.gz` | Optimized DPDFNet inference on compatible CPUs |
| `dpdfnet.onnx` | DPDFNet model validation and inference on CPUs without AVX2 or FMA |

Version 1.4.1 also provides a one-time `-upgrade-windows-x64.zip` for the in-app updaters in 1.3.1, 1.3.2 and 1.4.0. Those updaters only extract the original filenames. This archive contains the same files as the portable ZIP with the echo model under its previous name. On first launch the app verifies the model and renames it to `echo-weights.f32`. If a manual extraction left both files, the app removes a recognized obsolete copy only after verifying the new file. Older versions can update through 1.4.1 before installing later portable releases. Keep the 1.4.1 upgrade ZIP and its checksum available for that step.
