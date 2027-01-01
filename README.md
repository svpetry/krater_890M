# Krater 890M

Krater 890M is a fork of [Krater](https://github.com/syntstar/krater) optimized for Qwen4-35B-A3B inference on the integrated AMD Radeon 890M (`gfx1150`) under Windows 11. It builds Krater's HIP kernels for the 890M, selects that adapter even when a discrete GPU is installed, and serves the NVFP4 model with a merged DFlash 2 drafter at `http://127.0.0.1:1400/v1`. See the [Radeon 890M setup](krater/SETUP.md#radeon-890m).

<p>
  <img src="https://img.shields.io/badge/GPU-Radeon%20890M-ED1C24?logo=amd" alt="GPU: Radeon 890M">
  <img src="https://img.shields.io/badge/OS-Windows%2011-0078D4" alt="OS: Windows 11">
  <img src="https://img.shields.io/badge/ROCm-7.10.0-555555" alt="ROCm 7.10.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

Upstream Krater targets the RX 7900 XTX and is based on [Caldera](https://github.com/yassinsolim/caldera), the AMD port of [Basalt](https://github.com/jesdga95/basalt).

<p align="center">
  <a href="docs/krater/demo.mp4"><img src="docs/krater/demo.jpg" alt="Krater and llama.cpp generating the same program side by side" width="760"></a>
</p>

> [!NOTE]
> For Radeon GPUs other than the 890M and RX 7900 XTX, or for Linux, see [Caldera](https://github.com/yassinsolim/caldera).

## Features

- **Native RDNA kernels:** the `gfx1150` build uses WMMA for Qwen4 inference.
- **Speculative decoding:** the default Qwen4 NVFP4 pack uses Krater's merged DFlash 2 drafter.
- **Unified memory:** on the tested 64 GB system, the 890M kept all 10,240 Qwen4 experts GPU-accessible without a duplicate RAM copy.
- **OpenAI and Anthropic APIs:** streaming, tool calls, reasoning levels and images, plus a built-in web chat.
- **Conversation cache:** long chats continue without being processed again, even after a restart.
- **Scripted setup:** installs the toolchain into the repository folder, builds the engine, and downloads and verifies the models.

## Benchmarks

### Radeon 890M

Qwen4-35B-A3B NVFP4 with DFlash 2, 128K context and int8 KV on a Ryzen AI 9 HX 370 with 64 GB RAM, Windows 11. Both Krater builds ran the same six generation tasks (192 tokens each) and a 25,537-token retrieval prompt after warm-up. Prompt speed is the prompt length divided by client time to first token (TTFT).

| Engine | Generation (tok/s) | Prompt (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **Krater 890M** | **48.5** | **1,347** | **18.96 s** |
| Krater 890M before tuning (`d53f3fb`) | 47.7 | 869 | 29.38 s |

The optimized build returned the first token **10.42 seconds sooner** on the long prompt. Both builds returned identical answers on three retrieval prompts and four short checks. Sampled text varied on three generation tasks, so treat the small generation difference as indicative. See the [benchmark command and kernel settings](krater/SETUP.md#radeon-890m).

For comparison, an earlier run of llama.cpp ROCm b13791 with the Unsloth UD-Q4_K_M GGUF at 64K context measured 18.6 generated tok/s and 353 prompt tok/s. It found the hidden number in a 25,536-token prompt with a TTFT of 72.3 s.

### RX 7900 XTX (upstream Krater)

RX 7900 XTX, Ryzen 7 9800X3D, 64 GB DDR5-6400, Windows 11, single request, 128K context. Prompt speed and time to first token (TTFT) are measured with a prompt of about 25K tokens.

| Model | Engine | Generation (tok/s) | Prompt (tok/s) | TTFT |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | **Krater** | **370** | **7,250** | **3.7 s** |
| | llama.cpp | 145 | 3,077 | 8.7 s |
| Mistral 5 Nano 95B-A7B | **Krater** | **160** | **4,610** | **5.3 s** |
| | llama.cpp | 34 | 800 | 31.8 s |
| Muse Glimmer 1.5 30B | **Krater** | **108** | **1,539** | **16.4 s** |
| | llama.cpp | 73 | 1,012 | 24.9 s |

Quantization formats differ between the engines for Qwen4 and Muse Glimmer. See [benchmarks](docs/krater/benchmarks.md) for formats, settings, results by task and the comparison with Caldera.

## Requirements

- AMD Radeon 890M or RX 7900 XTX (24 GB) with a current Adrenalin driver
- Windows 11
- 64 GB of system RAM
- [Python](https://www.python.org/downloads/) 3.12 or newer (64-bit) and [Git](https://git-scm.com)
- [Visual Studio 2022 Build Tools](krater/SETUP.md#1-tools) with the C++ workload
- 15 GB of disk space for the toolchain and build, plus the [models](#models)

Other `gfx1100` cards and smaller amounts of RAM are untested.

## Quick start

Run in PowerShell:

```powershell
git clone https://github.com/svpetry/krater_890M.git
cd krater_890M

# Install the ROCm SDK and Python packages into this folder and build the engine
powershell -ExecutionPolicy Bypass -File krater\install.ps1

# Download and prepare a model
.venv\Scripts\python.exe krater\models.py qwen4 --port 1400

# Start the server
powershell -ExecutionPolicy Bypass -File krater\start.ps1
```

Open `http://127.0.0.1:1400` for the web chat. Close other programs that use the GPU before the model loads: Qwen4 reaches full speed when all of its experts fit in GPU-accessible memory. For the RX 7900 XTX, follow the [discrete GPU setup](krater/SETUP.md#rx-7900-xtx).

To stop the server, run `krater\stop.ps1` the same way. The [setup guide](krater/SETUP.md) covers each step and troubleshooting.

**Coding agents:** open the repository and ask the agent to read [AGENTS.md](AGENTS.md) and set up Krater.

## Models

The default 890M build serves Qwen4. The table also lists models available in the inherited RX 7900 XTX build.

| Model | `models.py` name | Presets | Pack | Disk space | License |
| --- | --- | --- | --- | ---: | --- |
| Qwen4-35B-A3B | `qwen4` | `qwen4-128k`, `qwen4-256k` | [NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 35 GB | Apache-2.0 |
| Mistral 5 Nano 95B-A7B | `mistral` | `mistral5-nano-128k`, `mistral5-nano-256k` | [MXFP4](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | 60 GB | [Mistral 5 Ecosystem](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
| Muse Glimmer 1.5 30B Heretic (uncensored) | `glimmer` | `glimmer-128k`, `glimmer-256k` | [NVFP4](https://huggingface.co/L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt) | 20 GB | Apache-2.0 |
| Qwen4-35B-A3B Heretic v3 (uncensored) | `qwen4-uncensored` | `qwen4-uncensored-128k`, `qwen4-uncensored-256k` | [NVFP4](https://huggingface.co/Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt) | 45 GB | Apache-2.0 |

All models support image input. The Qwen4 models temporarily need twice the listed disk space during setup. `qwen4-128k-busy` reserves more VRAM for other programs. The server loads one model at a time and switches when a request names another preset.

## API

Use any OpenAI-compatible client with the base URL `http://127.0.0.1:1400/v1`, any API key and a preset name as the model:

```powershell
$body = @{ model = "qwen4-128k"; messages = @(@{ role = "user"; content = "Hello!" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:1400/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

The Anthropic Messages API is available at `/v1/messages`. An example configuration for the [pi](https://github.com/earendil-works/pi) coding agent is in [krater/pi-models.example.json](krater/pi-models.example.json).

## Documentation

| | |
| --- | --- |
| [Setup guide](krater/SETUP.md) | Installation, settings and troubleshooting |
| [Benchmarks](docs/krater/benchmarks.md) | Method, formats and detailed results |
| [Changes from Caldera](docs/krater/changes.md) | Optimizations, fixes and known issues |
| [Configuration](docs/configuration/index.md) | All server and engine options (upstream) |
| [Running and API](docs/running.md) | API reference and features (upstream) |

The other pages in `docs/` are inherited from Caldera and Basalt and may not apply to Krater.

## Credits

- [Caldera](https://github.com/yassinsolim/caldera) (MIT): HIP port and RDNA kernels
- [Basalt](https://github.com/jesdga95/basalt) (MIT): engine, server, `.basalt` format and model packs
- [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): code and kernels used by Basalt
- [spark.cu](https://github.com/andginja/spark.cu) (MIT): EAGLE-3 drafter for Mistral 5 Nano
- [Valinor](https://github.com/chaples55/Avalon-TP) (MIT): column layout for Mistral 5 Nano's expert matrices
- DFlash 2 drafters by [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent), [quant-mind](https://huggingface.co/quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent) and [omkardamame](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v3)
- Model packs by [jesdga](https://huggingface.co/jesdga), [L3Digital](https://huggingface.co/L3Digital) and [Delamain21](https://huggingface.co/Delamain21)

## License

[MIT](LICENSE). Third-party notices, including the separately licensed Mistral chat template, are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Models are subject to their own licenses.
