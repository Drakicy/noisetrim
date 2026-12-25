# Echo cancellation models

These two neural networks were trained for NoiseTrim. Inference runs locally on the CPU. Input, training mixtures and audio processing use 48 kHz, in blocks of 480 samples. Both files store little-endian float32 parameters. Neither contains the training recordings.

| File | Learned parameters | SHA-256 |
| --- | ---: | --- |
| `weights.f32` | 249,386 | `7810bddc21c09f6faeffeedd38b645fc257219a63b1880293a59cae58f114608` |
| `recovery.f32` | 1,411 | `4ab3d9e603a55cfa191cacb1f93415149e15283afebd220eae44f09d59baa572` |

## What runs in a call

The adaptive filter estimates loudspeaker echo before either network runs. The first network receives 24 features in each of 48 bands. It uses a 128-unit global GRU and predicts the presence of local speech. The residual echo mask uses that shared context, neighboring bands, the previous embedding and a mean of four older embeddings. It uses only the current block and its history.

The second network adjusts level before synthesis when DPDFNet is active and the echo path is trusted. It has 25 inputs, hidden layers of 32 and 16 units and three output controls. The number of available speech estimates depends on how much of DPDFNet’s delay the speaker reference already needs. This stage never waits for a new frame.

The portable Windows build reads the first network from `resources/echo-weights.f32` and verifies its size and digest. Linux embeds it. Both builds embed the second network. Keep the executable and its model files together.

## Training and selection

We used PyTorch and the Rust signal-processing path. The first network started from random weights. Each of 20 epochs used the same 5,376 eight-second mixtures. Epoch 19 had the lowest loss on 256 separate development mixtures. The level network used the frozen echo canceller, 2,304 training mixtures and 328 development mixtures. Its selected epoch was 10 of 11. Mixtures reuse source recordings with different timing, rooms, gain, clipping, channel balance and codec settings.

The first network uses the synchronous training pass in the [architecture comparison](../../../docs/aec-research.md). It was trained on an intermediate copy of the signal path. For the second network we used the final playback clock and the selected first network, with an offset of 16,384 and a scale of two in [levels.py](../../../scripts/aec/levels.py).

On a separate 176-call development check, 128 replies had a measurable local target. With DPDFNet enabled, adding the level controller reduced the number losing more than 6 dB from 32 to 19. Median absolute level error in the first 120 ms fell from 5.13 dB to 1.42 dB. Median short-reply SDR declined from 7.42 to 7.04 dB. AEC output before DPDFNet was identical in both runs. These are development results with repeated voices and conditions.

The 2023 Challenge recordings, separate group-call dialogues, spontaneous conversation and measured room tests were reserved for evaluation. We split the dialogue corpus by conversation ID. Short synthetic phrases can repeat across IDs. The source checks therefore also compare waveforms across splits.

## Sources and attribution

- [Chorus-Duplex](https://huggingface.co/datasets/BiggestWave/Chorus-Duplex/tree/098c8e016f3dd36b2dcfdaff9de4d1aac978a462) by David (BiggestWave), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The training pool has 200 English and Mandarin synthetic conversations. We cropped, level-adjusted, encoded and mixed the channels, with particular attention to overlapping speech. Background variants credit [VOiCES](https://registry.opendata.aws/lab41-sri-voices/) by SRI International / Lab41, In-Q-Tel, CC BY 4.0.
- [CSTR VCTK v0.92](https://doi.org/10.7488/ds/2645) by Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald, University of Edinburgh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via the [humanify mirror](https://huggingface.co/datasets/humanify/vctk/tree/99d29e6b08cccd11306f2d8dbb85433602912308). We selected 21 training speakers, concatenated excerpts, adjusted levels and simulated acoustic paths.
- [Microsoft AEC Challenge](https://github.com/microsoft/AEC-Challenge/tree/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac), Ross Cutler et al., *ICASSP 2022 Acoustic Echo Cancellation Challenge*. We used the public 2022 test recordings for training and development. The training pool contains 201 speaker-only microphone and playback pairs and 157 local-only recordings from outside the development device selection. We cropped them and mixed in speech and simulated noise. See the [original terms and citations](https://github.com/microsoft/AEC-Challenge/blob/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac/README.md#dataset-licenses).

The source repository contains the training recipes, test protocols and pinned data revisions in `scripts/aec/`. DPDFNet has separate model credits.
