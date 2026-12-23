# <img src="assets/noisetrim.png" width="40" height="40" align="absmiddle" alt=""> NoiseTrim

NoiseTrim is a real-time microphone noise reduction app for Windows and Linux. It reduces rumble and background noise and offers optional echo cancellation and adjustable output level. All audio processing runs locally.

![NoiseTrim on Linux showing live audio and the processing controls](docs/images/noisetrim.png)

## Audio examples

These recordings come from NoiseTrim's paired speech tests. The processed clips shown here were generated with NoiseTrim 1.2.0 using its defaults. The processing delay is trimmed so each pair has the same duration.

| Background | Dataset SNR | Comparison | Original WAV | Processed WAV |
| --- | ---: | --- | --- | --- |
| Bus | 2.5 dB | [Before and after](docs/audio/bus-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p232_005.wav) | [After](docs/audio/p232_005-after.wav) |
| Cafeteria | 0 dB | [Before and after](docs/audio/cafeteria-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p226_008.wav) | [After](docs/audio/p226_008-after.wav) |
| Traffic | 0 dB | [Before and after](docs/audio/traffic-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p226_042.wav) | [After](docs/audio/p226_042-after.wav) |

The recordings are from Cassia Valentini-Botinhao's noisy speech database and are licensed under CC BY 4.0. [Recording sources and license](tests/fixtures/SOURCES.md)

The Linux CI job publishes the WAV pairs and MP4 comparisons in the `noisetrim-audio-examples` artifact. Each MP4 plays the original clip followed by the processed clip. To regenerate the examples locally with FFmpeg and the DejaVu Sans fonts installed, run

```sh
cargo test --release --locked --test stage_quality export_readme_audio_examples -- --ignored --exact
bash scripts/export-audio-videos.sh
```

## Linux benchmark

The released NoiseTrim 1.2.0 build ran in the tray on an AMD EPYC 9V74 VM with Debian 13 and PipeWire 1.4.2. The benchmark replayed excerpts from the 10 noisy speech fixtures twice per configuration through a 48 kHz mono capture path with a 10 ms PipeWire quantum. A delayed copy of simulated speaker playback was mixed into the input in both configurations.

| Processing | Median latency | Observed latency range | Average CPU usage |
| --- | ---: | ---: | ---: |
| Defaults (Rumble filter and Noise reduction) | 68.8 ms | 58.8–68.9 ms | 8.2% |
| Defaults with Echo cancellation and Auto level | 84.1 ms | 83.8–94.1 ms | 12.5% |

Latency is the measured time from the test input to the NoiseTrim virtual microphone, using 20 matched speech excerpts per configuration. CPU usage is for the NoiseTrim process, where 100% is one logical CPU. Results vary with hardware, audio devices, and buffer settings.

## Install

Get the Windows portable ZIP or Linux archive from [NoiseTrim Releases](https://github.com/Drakicy/NoiseTrim/releases).

- **Windows x64** · Extract the ZIP ending in `-windows-x64-portable.zip` into a writable folder and run `noisetrim.exe` on Windows 10 build 19041 or newer. Keep the [three model files](docs/releases.md#windows-model-files) in `resources` next to the executable. Settings are saved next to it in `noisetrim.ron`.
- **Linux x86-64** · Extract the archive and run `bin/noisetrim` from the extracted folder. The package targets glibc 2.39 or newer.

## Set up your microphone

1. With NoiseTrim **Off**, choose your physical microphone under **Input device**.
2. Switch to **Test** to hear the cleaned signal through your default speakers or headphones, then switch back to **Off** to change routing. Echo cancellation is inactive during Test. To test it, use **On** and record from the NoiseTrim output in another app.
3. Choose an **Output device** and switch to **On**. Select the corresponding recording device in the app you want to use.

On Linux, choose **NoiseTrim Microphone** as the output in NoiseTrim and as the input in the app you want to use. On Windows, choose a virtual audio cable's playback device as the output in NoiseTrim and select its paired recording device as the input in the other app.

NoiseTrim automatically watches **NoiseTrim Microphone** on Linux. On Windows, selecting an output saves its paired recording endpoint under **Listener device** when the software audio adapter exposes exactly one playback endpoint and one recording endpoint. With a match, NoiseTrim opens capture and playback when an app starts recording and releases both when the last recorder stops. Without a selected listener, NoiseTrim processes continuously while **On**. Choose a recording device under **Listener device** to override detection.

For an external output, choose its paired recording device as the **Listener device**, or choose **None** to process continuously while **On**.

If a selected audio device disconnects, NoiseTrim retries the same device in the background and resumes when the route is available.

## Processing controls

| Control | What it does |
| --- | --- |
| **Rumble filter** | Reduces low-frequency rumble with an adjustable cutoff. |
| **Echo cancellation** | Reduces speaker audio that leaks into your mic. **Speaker device** defaults to the system playback device. |
| **Noise reduction** | Reduces background noise at the selected strength. |
| **Output level** | Applies a fixed adjustment to the cleaned microphone signal. Use **−** and **+** for 1 dB steps or click the value to type it. |

Switch each cleanup stage on or off independently. Echo cancellation starts **Off** in a fresh profile. With NoiseTrim off, choose the speakers you use for calls under **Speaker device**. In **On** or **Test**, speak normally and adjust **Output level** while watching the segmented meter. It shows the live output after processing. The meter and processing graphs cover −60 to 0 dBFS.

## Signal processing

```mermaid
---
config:
  flowchart:
    nodeSpacing: 20
    rankSpacing: 22
---
flowchart TD
    Mic(["Microphone input<br/>48 kHz mono · 10 ms blocks"]) --> Low["Rumble filter<br/>Butterworth"]
    Low --> AEC["Echo cancellation<br/>Adaptive filter + dual-head GRU"]
    Speakers(["Selected speaker playback"]) -. reference .-> AEC
    AEC --> Denoise["Noise reduction<br/>DPDFNet-2 · 50 ms path"]
    Denoise --> Gain["Output level<br/>Fixed gain and peak protection"]
    Gain --> Device(["Selected output device"])
```

1. **Rumble filter** applies a second-order Butterworth high-pass filter to the microphone signal with a 12 dB/octave roll-off. The default cutoff is 80 Hz and can be set from 40 to 200 Hz. Moving the slider smoothly retunes the filter without delaying audio.
2. **Echo cancellation** aligns the selected playback mix to the microphone at 48 kHz. A linear adaptive filter removes the predictable echo. A causal recurrent network estimates residual echo suppression in 48 frequency bands and the likelihood of local speech. This stage runs before DPDFNet. NoiseTrim captures WASAPI loopback on Windows and a PulseAudio-compatible sink monitor on Linux. It tracks the two clocks independently. If playback arrives in late batches, NoiseTrim adapts the microphone delay to match. It keeps the learned echo path through short gaps when the timing stays consistent. If the device goes away, the aligned microphone continues through noise reduction. **Waiting for playback** means the device is open but a reference block is not yet available. **Test** bypasses echo cancellation. [Timing, tests and limitations](docs/echo-cancellation.md)
3. **Noise reduction** uses DPDFNet-2 at 48 kHz. A peak-limited boost brings quiet input toward −30 dBFS RMS, and NoiseTrim reverses that boost after the denoiser's delay. After a loud sound it recovers faster when the microphone itself has gone quiet. This keeps echo suppression from triggering an extra boost. **Strength** sets the attenuation limit. Turning noise reduction off or setting Strength to 0 dB bypasses the model and its delay. At the 100 dB default, the model runs at full strength. Intermediate values mix in a delay-aligned copy of the input. [DPDFNet on GitHub](https://github.com/ceva-ip/DPDFNet)
4. **Output level** ranges from **−24 to +24 dB**, defaults to **0 dB**, and is saved between launches. The output stage limits sample peaks to **−1 dBFS**. It uses up to 2 ms of the current block to ease into a peak, then restores the level gradually.

Typical processing delay is **77 ms** with both effects active, **50 ms** with noise reduction alone, **27 ms** with echo cancellation alone and **0 ms** with both off. Echo cancellation normally uses 25 ms for alignment and 2 ms for synthesis. Late loopback can add up to 39 ms of alignment. NoiseTrim crossfades changes in timing over one 10 ms block. Output level and peak protection add no delay. Audio devices and playback buffering can add latency.

On Linux and Windows x64, DPDFNet-2 uses Ceva's bundled W7A8 kernels on CPUs with AVX2 and FMA. When supported by the CPU, operating system, and build toolchain, the kernels use 256-bit AVX-VNNI or AVX512-VNNI dot products. The native AVX2 kernels handle other AVX2/FMA CPUs. Machines missing either AVX2 or FMA use the built-in Tract implementation.

With PipeWire, NoiseTrim captures and exposes its virtual microphone directly in the same graph with a requested 10 ms quantum. Processing runs on a separate worker. The render queue starts with two 10 ms hops of lead at that quantum, fills a missed deadline with silence and discards late audio. PulseAudio routing remains available.

On Windows, NoiseTrim requests the shortest shared WASAPI period on compatible 48 kHz float devices and uses a 20 ms endpoint buffer on the standard shared path. CPAL handles other formats and endpoints. Playback starts with one device period plus 10 ms of processing headroom when the period is known. The queue compensates for drift between the two devices, and missed playback slots are filled with silence. After consecutive misses, it rebuilds a small buffer before resuming.

## App settings

- **Start with the system** starts NoiseTrim in the system tray when you sign in. If the tray is unavailable, NoiseTrim opens its window.
- **Update automatically** is on by default. NoiseTrim checks for stable releases at launch and once a day, then downloads and verifies an available update in the background. Your previous update preference carries over.
- If NoiseTrim is **Off** or **Waiting for listener**, it installs the verified update immediately and reopens in the same window or tray mode. During a call or **Test**, installation waits. For continuous output, switch to **Off** when you're done.
- Use **Cancel** to discard a queued update. With automatic updates off, use **Check now** and then **Update now**. The same rules protect active audio.
- On desktops with a supported system tray, closing the window keeps NoiseTrim running in the tray. Use **Open** to restore the window or **Close** to quit.
- Starting NoiseTrim from its shortcut brings the existing window forward when it is already running.

## Build and test

```sh
cargo build --release --locked
cargo test --release --locked
```

Platform build requirements and packaging instructions are in the [release guide](docs/releases.md).

NoiseTrim is available under the [MIT license](LICENSE).
