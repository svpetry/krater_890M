# Changes from Caldera

Krater is based on Caldera commit `b1a4e80`.

## Radeon 890M fork

Krater 890M targets Qwen4-35B-A3B on the integrated Radeon 890M under Windows. It builds the HIP kernels for `gfx1150`, isolates the integrated adapter on multi-GPU systems, and uses the NVFP4 pack with Krater's merged DFlash 2 drafter. On the tested 64 GB system, the engine kept all 10,240 experts GPU-accessible and skipped the duplicate host copy. See the [890M setup and benchmark](../../krater/SETUP.md#radeon-890m).

## Optimizations

The following changes are inherited from upstream Krater, which targeted the RX 7900 XTX.

- **RDNA 3 kernels:** kernels translated from CUDA are replaced by native `gfx1100` versions that use WMMA and fit the card's cache sizes. This covers attention, dense products, experts, output head and vision encoder.
- **Fewer dispatches:** chains of small kernels are merged, because launching a kernel is expensive on Windows.
- **Drafters:** Qwen4 uses an average of three public DFlash 2 fine-tunes. Mistral 5 Nano uses its MTP block blended with an EAGLE-3 fine-tune. Sampling keeps the target model's distribution.
- **Mistral 5 Nano on GPU and CPU:** expert down matrices are stored by column, so columns with a zero activation (about five in six) are skipped. Prompt processing is split between CPU and GPU by measured cost, and frequently used experts stay in VRAM. Its matrix products take unrounded FP16 inputs where the buffer allows.

## Fixes

- **GPU loss on the first prompt (LiveKernelEvent 141):** registered host memory could alias device addresses in HIP on Windows. See [`host_alias.hpp`](../../include/basalt/gpu/host_alias.hpp).
- **NaN in Qwen4 prompt chunks of 255 to 1023 tokens:** avoided with `FP4_MIN_TOKENS = 64`.
- **Crash in Mistral 5 Nano with several images in one message:** experts could move between GPU and CPU while a prompt was still being read, and the request failed. They now keep their places until the prompt is finished.
- **Slow wake-ups while waiting for the GPU on Windows:** replaced by a custom wait.

## Known issues

- Performance is tuned for a single request at a time. Batching works but is not optimized.
- Qwen4 generation is about 20 % slower when not all experts fit in VRAM. This is decided when the model loads.
- Mistral 5 Nano at 256K context generates only 70 to 80 tok/s directly after a very long prompt, until its experts are back in VRAM.
- Without the `.mtp` file beside its pack, Mistral 5 Nano falls back to a slower drafter without a warning.
- The `moe_ffn_parity` test can hang the GPU. It is not registered with CTest.
- Other model families supported by Caldera are included but untested.

## Source code

Most new files are named `krater_*`, `*_g11.*`, `*_mx*` or `mxfp4_*`, and changes in existing files are marked with `Krater` comments. `BASALT_KRATER_*` environment variables disable individual optimizations or print timings. They are intended for development only.
