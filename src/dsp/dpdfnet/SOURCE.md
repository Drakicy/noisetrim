# DPDFNet-2 model

NoiseTrim bundles Ceva's `dpdfnet2_48khz_hr.onnx` under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Daniel Rika, Nino Sapir, and Ido Gus describe the model in *DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN*. [Code](https://github.com/ceva-ip/DPDFNet) · [Paper](https://arxiv.org/abs/2512.16420) · [Pinned model](https://huggingface.co/Ceva-IP/DPDFNet/blob/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet2_48khz_hr.onnx)

The ONNX file is unmodified. Its SHA-256 is `7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b`.

On Linux and Windows x64, NoiseTrim also includes the Ceva DPDFNet-2 W7A8
runtime from DPDFNet commit `8f26a6edbd0199778c19af83ac91672b4ed48ed6`.
[Pinned optimized runtime](https://github.com/ceva-ip/DPDFNet/tree/8f26a6edbd0199778c19af83ac91672b4ed48ed6/optimized_inference)

`native/manifest.json` pins the ONNX export and the float32 weights.
Linux uses fused assembly and Windows uses compiler intrinsics. Both can use
AVX-VNNI or AVX512-VNNI dot products in 256-bit registers. The dispatcher
checks CPU and operating system support before selecting a compiled variant.
The native AVX2 kernels and the Tract ONNX runner cover older CPUs.
The ONNX model, native source and weights share the Apache 2.0 license in `src/dsp/dpdfnet/LICENSE-Apache`.

The native backend loads the generated initial state directly. NoiseTrim’s model tests compare that state against the pinned ONNX export.
