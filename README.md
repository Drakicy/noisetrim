# <img src="assets/noisetrim.png" width="40" height="40" align="absmiddle" alt=""> NoiseTrim

NoiseTrim is a real-time microphone noise reduction app for Windows and Linux. It reduces rumble and background noise and offers optional echo cancellation and adjustable output gain. All audio processing runs locally.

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

Get the Windows ZIP or Linux archive from [NoiseTrim Releases](https://github.com/Drakicy/NoiseTrim/releases).

- **Windows x64** · Extract the ZIP into a writable folder and run `noisetrim.exe` on Windows 10 build 19041 or newer. Keep the `resources` folder next to the executable. Settings are saved next to it in `noisetrim.ron`.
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
| **Output gain** | Applies a fixed adjustment to the cleaned microphone signal. Use **−** and **+** for 1 dB steps or click the value to type it. |

Switch each cleanup stage on or off independently. Echo cancellation starts **Off** in a fresh profile. With NoiseTrim off, choose the speakers you use for calls under **Speaker device**. In **On** or **Test**, the output meter fills with the live level. The white line shows the average output level over the last 400 ms. Speak normally and adjust **Output gain** while watching the line. The output meter and processing graphs show levels from −60 to 0 dBFS. The white line stays at the left edge at −60 dBFS and below.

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
    Low --> AEC["Echo cancellation<br/>LocalVQE 2.7K"]
    Speakers(["Selected speaker playback"]) -. reference .-> AEC
    AEC --> Denoise["Noise reduction<br/>DPDFNet-2 · 50 ms path"]
    Denoise --> Gain["Output gain<br/>Fixed gain and peak protection"]
    Gain --> Device(["Selected output device"])
```

1. **Rumble filter** applies a second-order Butterworth high-pass filter to the microphone signal with a 12 dB/octave roll-off. The default cutoff is 80 Hz and can be set from 40 to 200 Hz.
2. **Echo cancellation** runs LocalVQE v1.4-AEC 2.7K directly on the 48 kHz microphone and speaker-reference streams. It subtracts estimated speaker echo across the microphone bandwidth before noise reduction and adds 2 ms of filter buffering. NoiseTrim resamples the speaker reference to track the microphone clock and holds the microphone by 25 ms to keep short echoes causal through callback jitter. This delay stays fixed whenever echo cancellation is on, including before the reference connects and while it is missing. During a callback gap it retains the estimated echo tail. If the device disconnects, it fades to the delay-matched microphone signal before noise reduction. NoiseTrim reads the selected speaker mix through WASAPI loopback on Windows and a PulseAudio-compatible sink monitor on Linux. **Test** mode bypasses echo cancellation and its delay. In **On** mode, an unavailable reference or a reference pointing to NoiseTrim's own output leaves the microphone on the delay-matched path. The reference stream follows capture and closes when the last listener stops. [LocalVQE](https://github.com/localai-org/LocalVQE)
3. **Noise reduction** uses DPDFNet-2 at 48 kHz. A peak-limited boost brings quiet input toward −30 dBFS RMS, and NoiseTrim reverses that boost after the denoiser's delay. **Strength** sets the attenuation limit. Turning noise reduction off or setting Strength to 0 dB bypasses the model and its delay. At the 100 dB default, the model runs at full strength. Intermediate values mix in a delay-aligned copy of the input. [DPDFNet on GitHub](https://github.com/ceva-ip/DPDFNet)
4. **Output gain** ranges from **−24 to +24 dB**, defaults to **0 dB**, and is saved between launches. The white marker shows rolling RMS after gain and peak protection. The output stage protects against peaks above **−1 dBFS**.

Noise reduction adds 50 ms of processing delay while active. Echo cancellation adds 25 ms of alignment and 2 ms of echo-filter buffering. The total processing delay is 77 ms with both active, 50 ms with noise reduction alone, 27 ms with echo cancellation alone, and 0 ms with both off. When you toggle either effect during capture, NoiseTrim crossfades between the two microphone timings over one 10 ms block. Output gain and peak protection run on the existing block and add no lookahead. Audio devices and playback buffering can add latency.

On Linux and Windows x64, DPDFNet-2 uses Ceva's bundled W7A8 kernels on CPUs with AVX2 and FMA. When supported by the CPU, operating system, and build toolchain, the kernels use 256-bit AVX-VNNI or AVX512-VNNI dot products. The native AVX2 kernels handle other AVX2/FMA CPUs. Machines missing either AVX2 or FMA use the built-in Tract implementation.

With PipeWire, NoiseTrim captures and exposes its virtual microphone directly in the same graph with a requested 10 ms quantum. Processing runs on a separate worker. The render queue starts with two 10 ms hops of lead at that quantum, fills a missed deadline with silence and discards late audio. PulseAudio routing remains available.

On Windows, NoiseTrim requests the shortest shared WASAPI period on compatible 48 kHz float devices and uses a 20 ms endpoint buffer on the standard shared path. CPAL handles other formats and endpoints. Playback starts with one device period plus 10 ms of processing headroom when the period is known. The queue compensates for drift between the two devices, and missed playback slots are filled with silence. After consecutive misses, it rebuilds a small buffer before resuming.

## App settings

- **Start with the system** starts NoiseTrim in the system tray when you sign in. If the tray is unavailable, NoiseTrim opens its window.
- **Check for updates automatically** checks at launch and once a day while the app runs. **Check now** checks on demand. When an update is available, **Update now** downloads and verifies it, replaces the executable, and reopens NoiseTrim.
- On desktops with a supported system tray, closing the window keeps NoiseTrim running in the tray. Use **Open** to restore the window or **Close** to quit.
- Starting NoiseTrim from its shortcut brings the existing window forward when it is already running.

## Build and test

```sh
cargo build --release --locked
cargo test --release --locked
```

Platform build requirements and packaging instructions are in the [release guide](docs/releases.md).

NoiseTrim is available under the [MIT license](LICENSE).
