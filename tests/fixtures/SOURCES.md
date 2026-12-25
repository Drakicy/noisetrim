# Audio stage fixtures

The `voicebank/clean/` and `voicebank/noisy/` folders contain matching, unmodified 48 kHz mono 16-bit PCM WAV files from Cassia Valentini-Botinhao's *Noisy speech database for training speech enhancement algorithms and TTS models*, University of Edinburgh Centre for Speech Technology Research, 2017. The speech comes from the CSTR VCTK corpus, the environmental noise comes from DEMAND, and the babble condition uses the dataset's synthesized speech babble. [Dataset](https://doi.org/10.7488/ds/2117) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CSTR VCTK](https://doi.org/10.7488/ds/1994) · [DEMAND](https://doi.org/10.5281/zenodo.1227121)

| Filename | Noise | Listed SNR | Dataset split |
| --- | --- | ---: | --- |
| `p232_005.wav` | Bus | 2.5 dB | Test |
| `p232_014.wav` | Living room | 2.5 dB | Test |
| `p257_009.wav` | Café | 2.5 dB | Test |
| `p257_017.wav` | Office | 2.5 dB | Test |
| `p257_022.wav` | Public square | 2.5 dB | Test |
| `p226_004.wav` | Babble | 0 dB | 28-speaker training |
| `p226_008.wav` | Cafeteria | 0 dB | 28-speaker training |
| `p226_042.wav` | Traffic | 0 dB | 28-speaker training |
| `p236_028.wav` | Metro | 0 dB | 28-speaker training |
| `p236_040.wav` | Station | 0 dB | 28-speaker training |

The noise and SNR labels come from `log_testset.txt` and `log_trainset_28spk.txt`. [Condition logs](https://datashare.ed.ac.uk/bitstreams/11185dc8-9cf1-405b-b858-35bd6a04aedd/download)

The test recordings come from `clean_testset_wav.zip` and `noisy_testset_wav.zip`. [Clean test archive](https://datashare.ed.ac.uk/bitstreams/dec213d3-bf57-4777-9663-c24bdce92d5e/download) · [Noisy test archive](https://datashare.ed.ac.uk/bitstreams/13c1bfbf-14a6-41db-9b41-8f7310f01ad5/download)

The training recordings come from `clean_trainset_28spk_wav.zip` and `noisy_trainset_28spk_wav.zip`. [Clean training archive](https://datashare.ed.ac.uk/bitstreams/245452b6-6235-44b6-a6f9-e7eb19797769/download) · [Noisy training archive](https://datashare.ed.ac.uk/bitstreams/ecb5a102-bb00-46d3-8af5-40c79823b837/download)

The low-cut test mixes a 30 Hz tone into clean speech and checks that the filter attenuates the tone more than the speech. The denoiser test checks for an improvement in SI-SDR on at least 5 of the 10 noisy recordings.

The Output level test lowers clean speech to about −34 dBFS RMS, applies +10 dB and checks the level change and peak ceiling. A separate noise reduction test checks that quiet speech recovers after a loud syllable.

The README examples use the original noisy recordings `p232_005`, `p226_008`, and `p226_042`. NoiseTrim's default processing produces the matching `-after.wav` files. The exported clips have the same duration as the originals, with the processing delay trimmed for comparison.

The [speaker echo example](../../scripts/aec/example.py) mixes the clean `p226_008` recording through three simulated speaker paths at 36, 67 and 94 ms. The clean `p257_009` track starts at 3 seconds at half amplitude. We replayed this mixture with the original playback reference in 10 ms packets, with echo cancellation and noise reduction on. The output uses the same gain as the input and compensates for processing delay.
