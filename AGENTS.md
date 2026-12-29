# AGENTS.md

Krater is a fork of Caldera (AMD port of Basalt) originally optimized for the RX 7900 XTX (`gfx1100`, 24 GB) on Windows 11, with HIP from the ROCm SDK 7.10.0 wheels. This fork defaults to the Radeon 890M (`gfx1150`) and Qwen4-35B-A3B. Start with [README.md](README.md) and the [Radeon 890M setup](krater/SETUP.md#radeon-890m). The pages in `docs/` are upstream's; where they disagree with README.md or krater/SETUP.md, those two win.

## If the user wants Krater set up on the RX 7900 XTX

Follow [krater/SETUP.md](krater/SETUP.md) step by step. In short:

1. **Check the PC first:** GPU is an RX 7900 XTX, Windows 11, 64-bit Python 3.12+, Git, Visual Studio 2022 Build Tools with C++, free disk space (15 GB, plus 70 GB for Qwen4, 60 GB for Mistral, 20 GB for Glimmer, 95 GB for `qwen4-uncensored`), RAM (64 GB for Mistral). Tell the user what is missing, and ask before you install system-wide tools.
2. **Ask which models** they want. `qwen4` is the default. `glimmer` and `qwen4-uncensored` are uncensored versions, and Mistral has its own license: say so.
3. `powershell -ExecutionPolicy Bypass -File krater\install.ps1 -Arch gfx1100` (downloads several GB, then compiles for some minutes: run it in the background with a generous timeout).
4. `.venv\Scripts\python.exe krater\models.py qwen4` (tens of GB: background as well).
5. `powershell -ExecutionPolicy Bypass -File krater\start.ps1 -Arch gfx1100` keeps running: start it in the background or in a window of its own.
6. **Before the model loads, ask the user to close browser, chat apps and games.** If the server prints "experts fit in VRAM, so writing is slower", stop it, free video memory and start it again. **Verify** with `.venv\Scripts\python.exe krater\bench.py qwen4-128k` and compare with the table in SETUP.md. The number hidden in the long prompt must be found. Report the measured values, not the documented ones.
7. Connect the user's client: base URL `http://127.0.0.1:8085/v1`, any key, model `qwen4-128k`. For pi, merge `krater/pi-models.example.json` into the existing file; do not overwrite it.

For other GPUs or Linux, see [Caldera](https://github.com/yassinsolim/caldera).

## Rules for this card

- **One GPU job at a time.** No tests or benchmarks beside a running server.
- **Never run `moe_ffn_parity`**: it hung the GPU.
- Keep `FP4_MIN_TOKENS = 64` (`src/models/qwen4exp/prefill/layout.hpp`): with the original 1024, prompt chunks of 255 to 1023 tokens produced NaN.
- Keep the SDK's `amdhip64_7.dll` beside the program.
- After a driver reset, restart the server and check with a short request before going on. A reboot is rarely needed.
- On Windows, a kernel launch is expensive and registered host memory can alias device addresses (`include/basalt/gpu/host_alias.hpp`). Read that file before you touch host memory.

## Changing the code

- C++/HIP engine: `src/`, `include/`; model code: `src/models/<model>`; Python server: `serve/`; pack tools: `tools/`; setup: `krater/`.
- `qwen4exp` is Qwen4, `mistral5` is Mistral 5 Nano, `museglimmer` is Muse Glimmer. `.cu` files are compiled as HIP through `include/basalt/gpu/runtime.hpp`.
- Build with `powershell -ExecutionPolicy Bypass -File krater\build.ps1` (`-Arch gfx1100` for the RX 7900 XTX); `-Targets basalt,dec_gdn_parity` builds selected targets. Some parity tests fail on the RX 7900 XTX by small rounding differences, so compare with the unchanged version.
- Measure before and after with the same prompts, in alternating order, and check the output quality, not only the speed.
- `BASALT_KRATER_*` environment variables switch single optimizations off. Search the source for the one you need.
