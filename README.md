# <img src="assets/noisetrim.png" width="40" height="40" align="absmiddle" alt=""> NoiseTrim

NoiseTrim cleans up microphone audio in real time on Windows and Linux. It reduces rumble and background noise, cancels speaker echo and lets you adjust the output level. All audio processing runs locally at 48 kHz.

[**Download for Windows x64**](https://github.com/Drakicy/noisetrim/releases/download/v1.6.0/noisetrim-1.6.0-windows-x64-portable.zip) · [**Download for Linux x86-64**](https://github.com/Drakicy/noisetrim/releases/download/v1.6.0/noisetrim-1.6.0-linux-x86_64.tar.gz) · [Release notes and checksums](https://github.com/Drakicy/noisetrim/releases/tag/v1.6.0)

![NoiseTrim on Linux showing live audio and the processing controls](docs/images/noisetrim.png)

## What's new in 1.6.0

- **Clearer replies on speakers.** The new 48 kHz echo canceller tracks stereo playback and uses two small neural networks to reduce echo and preserve your voice when people talk over each other. [Listen to a reply](#audio-examples) · [See the results](#performance-at-48-khz)
- **Less buffering.** With on-time playback, echo cancellation adds **0 ms**. With noise reduction on, the two stages share a 50 ms delay. Hover over **Speaker device** during playback to see the extra buffering on your device.
- **Version beside Check now.** The update row shows the installed version, confirms when it’s current and shows both versions when an update is available.

**Using speakers for a call?** With NoiseTrim **Off**, choose the device playing the call under **Speaker device**. Enable **Echo cancellation** and **Noise reduction**, then switch to **On**. To hear the result, record the output in a second app. **Test** bypasses echo cancellation. If your headphones keep playback out of the microphone, leave echo cancellation off.

## Install or update

- **Windows x64** · Extract the portable ZIP into a writable folder and run `noisetrim.exe` on Windows 10 build 19041 or newer. Keep the [three model files](docs/releases.md#windows-model-files) in `resources` next to the executable. Settings are saved next to it in `noisetrim.ron`.
- **Linux x86-64** · Extract the archive and run `bin/noisetrim` from the extracted folder. The package targets glibc 2.39 or newer. See the [installation guide](docs/releases.md#linux-x86-64) for dependencies and checksum verification.

**Already installed?** With automatic updates on, NoiseTrim 1.5.0 downloads and verifies the update in the background. It waits until the microphone is **Off** or **Waiting for listener** before restarting. For manual updates or version 1.4.1, finish recording and use **Check now** and **Update now**. On Windows, versions 1.3.1 through 1.4.0 install 1.4.1 first.

## Audio examples

**Speaker echo during a reply** · [Before and after](docs/audio/echo-before-after.mp4) · [Microphone WAV](docs/audio/echo-before.wav) · [NoiseTrim WAV](docs/audio/echo-after.wav)

The first voice is coming from the speakers. A second person speaks into the microphone about 3.6 seconds in. Listen for that second voice in the processed half. The quiet opening is intentional. This example uses a simulated room, a 48 kHz playback reference and NoiseTrim 1.6.0 with echo cancellation and noise reduction on.

The three examples below use the default rumble filter and noise reduction with echo cancellation off. Each comparison plays the original followed by the cleaned signal at the same gain, with the processing delay trimmed.

| Background | Dataset SNR | Comparison | Original WAV | Processed WAV |
| --- | ---: | --- | --- | --- |
| Bus | 2.5 dB | [Before and after](docs/audio/bus-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p232_005.wav) | [After](docs/audio/p232_005-after.wav) |
| Cafeteria | 0 dB | [Before and after](docs/audio/cafeteria-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p226_008.wav) | [After](docs/audio/p226_008-after.wav) |
| Traffic | 0 dB | [Before and after](docs/audio/traffic-before-after.mp4) | [Before](tests/fixtures/voicebank/noisy/p226_042.wav) | [After](docs/audio/p226_042-after.wav) |

The recordings are from Cassia Valentini-Botinhao's noisy speech database and are licensed under CC BY 4.0. [Recording sources and license](tests/fixtures/SOURCES.md)

Linux CI publishes the three background noise examples in the `noisetrim-audio-examples` artifact. To regenerate all four examples locally, install FFmpeg, the DejaVu Sans fonts and the [Python dependencies for the echo replay](scripts/aec/README.md#listen-to-a-call). The examples use recordings already in this repository.

```sh
cargo test --release --locked --test stage_quality export_readme_audio_examples -- --ignored --exact
python scripts/aec/example.py
bash scripts/export-audio-videos.sh
```

## Performance at 48 kHz

### Speaker echo and local replies

We replayed the same audio through 1.5.0 and 1.6.0 with echo cancellation and noise reduction enabled. The speaker-only tests use real microphone and loudspeaker recordings from the [2023 Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge). For reply tests, we added a known local voice so we could measure how much of it survived. A 6 dB loss roughly halves the voice amplitude.

| Test | 1.5.0 | 1.6.0 |
| --- | ---: | ---: |
| Median playback reduction, second half of 300 recordings | 46.5 dB | 67.7 dB |
| Median playback reduction, first second of the same recordings | 45.6 dB | 33.6 dB |
| Replies losing over 6 dB after 3 seconds of playback | 212 of 600 | 104 of 600 |
| Short replies losing over 6 dB | 97 of 170 | 43 of 170 |
| Replies losing over 6 dB with two remote talkers | 34 of 136 | 5 of 136 |

**The first second is harder.** Echo can be more audible while the filter learns the room. When a reply started just 300 ms into playback, the first 120 ms of speech lost over 6 dB in 46.8% of trials, up from 39.7%. A notification coinciding with a quiet reply can also soften the first syllable. The speech recognition tests showed no clear improvement in word accuracy.

These are full output results. With noise reduction off, median playback reduction after warm-up changed from 21.4 to 23.1 dB. The 95% interval for that change included zero. [How the tests work](scripts/aec/README.md) · [Model and training](src/dsp/echo/SOURCE.md)

### Buffering and processing time

For on-time 10 ms playback packets, the measured processing delay fell from **27 to 0 ms** with echo cancellation alone and from **77 to 50 ms** with noise reduction enabled. In all 3,254 standard replays, echo cancellation fit within the denoiser’s existing 50 ms delay. Very late playback can require up to 15 ms more. These figures exclude block collection, computation, devices and calling apps. [Timing measurements](docs/echo-cancellation.md#where-the-delay-goes)

On one AMD EPYC 9V74 virtual CPU running Linux, median CPU time per 10 ms block rose from 0.69 to 0.78 ms with both stages on and stereo playback arriving every 10 ms. With 60 ms playback packets it rose from 0.67 to 2.28 ms. Across all timing scenarios, 43 of 61,600 blocks exceeded 10 ms of elapsed time in 1.6.0, compared with 25 in 1.5.0. Hover over the meter beneath **Output level** to check for dropouts on your system.

<details>
<summary>Earlier Linux measurements through 1.5.0</summary>

### Linux CPU usage

We tested the packaged Linux releases with rumble filtering, echo cancellation and noise reduction enabled. A client recorded the virtual microphone while local speech and a delayed copy of speaker playback fed the input. The output level was 0 dB.

| NoiseTrim version | Median CPU in the tray | Range across six runs | Median CPU with software-rendered window |
| --- | ---: | ---: | ---: |
| 1.3.2 | 16.3% | 14.4–17.9% | 56.0% |
| 1.4.1 | 9.0% | 8.4–11.3% | 49.2% |
| 1.5.0 | 9.6% | 9.1–12.9% | 50.4% |

100% is one logical CPU. Each run measured the whole NoiseTrim process for 30 seconds after warm-up on an AMD EPYC 9V45 VM with PipeWire 1.4.2 and a 10 ms quantum. We rotated the version order across six tray runs and three visible-window runs per release. The visible window used Mesa llvmpipe for software rendering. Hardware acceleration and device settings can change these numbers.

### Virtual microphone delay in 1.5.0

| Active processing | Median delay | Observed range |
| --- | ---: | ---: |
| Rumble filter and noise reduction | 70.0 ms | 59.9–90.0 ms |
| Rumble filter, echo cancellation and noise reduction | 87.0 ms | 86.8–107.0 ms |

We recorded the simulated microphone and NoiseTrim output on two channels of the same PipeWire stream. We matched 40 one-second speech windows per configuration by cross-correlation. These delays include PipeWire buffering. Physical devices and calling apps can add more latency.

</details>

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
    AEC --> Denoise["Noise reduction<br/>DPDFNet-2 · 50 ms path<br/>Voice level recovery during echo"]
    Denoise --> Gain["Output level<br/>Fixed gain and peak protection"]
    Gain --> Device(["Selected output device"])
```

1. **Rumble filter** applies a second-order Butterworth high-pass filter to the microphone signal with a 12 dB/octave roll-off. The default cutoff is 80 Hz and can be set from 40 to 200 Hz. Moving the slider smoothly retunes the filter without delaying audio.
2. **Echo cancellation** compares the microphone with the selected speaker playback at 48 kHz. A stereo adaptive filter predicts the room echo. A causal recurrent network estimates residual suppression in 48 frequency bands and detects local speech. NoiseTrim captures WASAPI loopback on Windows and a PulseAudio-compatible sink monitor on Linux. It tracks the two clocks independently and keeps the learned room response through short gaps when timing stays consistent. **Waiting for playback** means the device is open but a reference block is not yet available. **Test** bypasses echo cancellation. [Timing, tests and limitations](docs/echo-cancellation.md)
3. **Noise reduction** uses DPDFNet-2 at 48 kHz. A peak-limited boost brings quiet input toward −30 dBFS RMS, and NoiseTrim reverses that boost after the denoiser's delay. After a loud sound it recovers faster when the microphone itself has gone quiet. This keeps echo suppression from triggering an extra boost. **Strength** sets the attenuation limit. Turning noise reduction off or setting Strength to 0 dB bypasses the model and its delay. At the 100 dB default, the model runs at full strength. Intermediate values mix in a delay-aligned copy of the input. [DPDFNet on GitHub](https://github.com/ceva-ip/DPDFNet)
4. **Output level** ranges from **−24 to +24 dB**, defaults to **0 dB**, and is saved between launches. The output stage limits sample peaks to **−1 dBFS**. It uses up to 2 ms of the current block to ease into a peak, then restores the level gradually.

With on-time playback, processing delay is **0 ms** with noise reduction off and **50 ms** with it on, regardless of the echo switch. If a driver repeatedly delivers playback after the echo reaches the microphone, NoiseTrim can hold the microphone to align the two. The total delay is the larger of that hold and the noise reducer's delay. The hold is capped at 65 ms. These figures exclude 10 ms block collection, computation time, host and device buffering, and the calling app.

On Linux and Windows x64, DPDFNet-2 uses Ceva's bundled W7A8 kernels on CPUs with AVX2 and FMA. When supported by the CPU, operating system, and build toolchain, the kernels use 256-bit AVX-VNNI or AVX512-VNNI dot products. The native AVX2 kernels handle other AVX2/FMA CPUs. Machines missing either AVX2 or FMA use the built-in Tract implementation.

With PipeWire, NoiseTrim captures and exposes its virtual microphone directly in the same graph with a requested 10 ms quantum. Processing runs on a separate worker. The render queue starts with two 10 ms hops of lead at that quantum, fills a missed deadline with silence and discards late audio. PulseAudio routing remains available.

On Windows, NoiseTrim requests the shortest shared WASAPI period on compatible 48 kHz float devices and uses a 20 ms endpoint buffer on the standard shared path. CPAL handles other formats and endpoints. Playback starts with one device period plus 10 ms of processing headroom when the period is known. The queue compensates for drift between the two devices, and missed playback slots are filled with silence. After consecutive misses, it rebuilds a small buffer before resuming.

## App settings

- **Start with the system** starts NoiseTrim in the system tray when you sign in. If the tray is unavailable, NoiseTrim opens its window.
- **Update automatically** is on by default. NoiseTrim checks for stable releases at launch and once a day, then downloads and verifies an available update in the background. Your previous update preference carries over.
- The text beside **Check now** shows the installed version. If a download or error message is showing, hover over the **Update automatically** label to see the version.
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
