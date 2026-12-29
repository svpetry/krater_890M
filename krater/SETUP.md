# Setting Krater up

For Windows 11. All commands run in PowerShell from the repository folder. Everything Krater installs stays in that folder: `.rocm` (SDK), `.venv` (server packages), `build`, `bin`, `models`, `conversations`.

Choose a short path without spaces, such as `D:\krater`: the SDK contains long file names.

## Radeon 890M

Install the prerequisites in [Tools](#1-tools). Allow about 85 GB of free disk space during setup; `models.py` downloads the NVFP4 pack and writes a second pack containing Krater's DFlash 2 drafter.

```powershell
powershell -ExecutionPolicy Bypass -File krater\install.ps1
.venv\Scripts\python.exe krater\models.py qwen4 --port 1400
powershell -ExecutionPolicy Bypass -File krater\start.ps1
```

Krater 890M is optimized for the integrated Radeon 890M on Windows. The default build targets `gfx1150` and includes Qwen4 only. The launcher checks that just the `gfx1150` adapter is visible to the engine, even when a discrete GPU is also installed. When all experts fit in GPU-accessible shared memory, the engine skips the duplicate host copy. If another server is already listening on port 1400, stop it before starting Krater.

Use `http://127.0.0.1:1400/v1` with model `qwen4-128k`. The model loads on the first request. For a benchmark with this server:

```powershell
.venv\Scripts\python.exe krater\bench.py qwen4-128k --url http://127.0.0.1:1400
```

On a Ryzen AI 9 HX 370 with 64 GB RAM, the 890M averaged **47.7 generated tokens/s** in Krater versus **18.6 tokens/s** in llama.cpp ROCm b13791, across the same six prompts capped at 192 generated tokens each. The 25,536-token retrieval prompt took **29.9 s** to first token in Krater and **72.3 s** in llama.cpp; both found the hidden number. Krater used NVFP4 with its merged DFlash 2 drafter at 128K context; llama.cpp used the Unsloth UD-Q4_K_M GGUF at 64K context.

## RX 7900 XTX

The settings and benchmark expectations below are for the discrete `gfx1100` card. Use a separate working copy if you also set up the 890M; each target uses its own ROCm library wheels.

## 1. Tools

| Tool | How to get it | Check |
| :-- | :-- | :-- |
| Git | `winget install Git.Git` | `git --version` |
| Python 3.12 or newer, 64-bit | `winget install Python.Python.3.14` | `python --version` |
| Visual Studio 2022 Build Tools with C++ | command below | `install.ps1` tells you if it is missing |
| AMD driver | Tested with Adrenalin 26.12.1 | |

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Open a new PowerShell window afterwards. A separate HIP SDK or ROCm installation is not needed.

## 2. SDK, packages and build

```powershell
powershell -ExecutionPolicy Bypass -File krater\install.ps1 -Arch gfx1100
```

1. Installs AMD's ROCm SDK 7.10.0 wheels for `gfx110X` into `.rocm` (about 9 GB) and unpacks the compiler.
2. Installs the server's packages into `.venv`.
3. Builds `bin\basalt.exe` and copies the SDK's `amdhip64_7.dll` beside it. That copy matters: Windows may have another version of the DLL in `System32`.

The compiler prints many warnings; only `error:` counts. If the PC runs out of memory while building, use `-Jobs 6`. To build again after a code change, run `powershell -ExecutionPolicy Bypass -File krater\build.ps1 -Arch gfx1100`.

## 3. Models

```powershell
.venv\Scripts\python.exe krater\models.py qwen4
.venv\Scripts\python.exe krater\models.py mistral glimmer        # optional, any time later
```

Add `--models E:\models` to store them elsewhere, and use the same option every time. The script

- downloads the pinned versions from Hugging Face and checks their SHA-256,
- **Qwen4:** averages three public DFlash 2 drafters (0.34 / 0.33 / 0.33) and writes `...-krater.basalt`, the pack with that drafter. The downloaded original can be deleted afterwards,
- **Mistral:** blends the pack's MTP block half and half with an EAGLE-3 fine-tune and writes `...basalt.mtp` beside the pack. Keep the two files together and do not rename them,
- writes `krater\config.json` with a preset for every model it finds. Running it again replaces that file.

An interrupted download continues when you run the command again.

## 4. Start and check

```powershell
powershell -ExecutionPolicy Bypass -File krater\start.ps1 -Arch gfx1100
```

The first line names the HIP device in use. A Ryzen's integrated graphics often is device 0, so the script looks for the `gfx1100` card and shows HIP only that one. With two such cards, choose with `-Device N`.

The model loads on the first request, which takes a while from a cold disk. Open <http://127.0.0.1:8085> for the web chat, or run in a second window:

```powershell
.venv\Scripts\python.exe krater\bench.py qwen4-128k
```

**Close your browser, chat apps and games before the model loads.** Qwen4 only reaches full speed when all of its experts fit in video memory. A browser and Discord can be enough to prevent that.

Expected results on the [benchmark system](../docs/krater/benchmarks.md#setup), from the second run on:

| Model | Writing, average | Reading about 25k tokens |
| :-- | --: | --: |
| `qwen4-128k` | 350 to 380 tokens/s | about 7,000 tokens/s |
| `mistral5-nano-128k` | 150 to 170 tokens/s | about 4,600 tokens/s |
| `glimmer-128k` | 100 to 130 tokens/s | about 1,500 tokens/s |

Stop the server with `powershell -ExecutionPolicy Bypass -File krater\stop.ps1`. It saves open conversations first. After ten idle minutes the model leaves the video memory by itself.

## When something goes wrong

| What you see | What to do |
| :-- | :-- |
| `HIP sees no gfx1100 card` | Update the AMD driver and restart. `.rocm\Lib\site-packages\_rocm_sdk_devel\bin\hipInfo.exe` lists what HIP sees |
| pip cannot unpack the SDK, "path too long" | Move the repository to a shorter path, or enable long paths in Windows |
| The build stops with an error | Run `powershell -ExecutionPolicy Bypass -File krater\build.ps1` again and read the first `error:`. After changing the SDK or Visual Studio, delete `build` first |
| `is damaged or another version` | Delete the named file and run `models.py` again |
| Qwen4 writes about 300 instead of 370 tokens/s | Not every expert fits in video memory; the server prints a note when it loads. Close the browser, chat apps and games, **then stop and start Krater**: the split is decided at loading. 88 missing experts out of 10,240 cost about 20 % |
| Qwen4 is much slower still | The config must point to `...-krater.basalt`, the pack with the merged drafter |
| Mistral writes about 80 to 100 tokens/s | The `.mtp` file is missing beside the pack, or RAM is short and Windows is swapping |
| Out of memory, or the desktop stutters | Use the `-busy` preset, or raise `vram-reserve-mib` in `krater\config.json` |
| Port 8085 is taken | `models.py ... --port 8086` writes another port |
| The screen goes black for a moment and the request fails | The driver reset the card. Stop Krater, start it again, and check for a driver other than the one above |

## Settings worth knowing

They live in `krater\config.json`; the [configuration reference](../docs/configuration/index.md) has all of them.

| Setting | Default | Meaning |
| :-- | :-- | :-- |
| `kv` | `int8` at 128k, `nvfp4` at 256k (Qwen4) | Format of the context memory. Smaller fits more context |
| `vram-reserve-mib` | 700 (`-busy`: 1500) | Video memory left to other programs |
| `idle-unload` | 600 | Seconds until an idle model is unloaded |
| `resident-experts` | true | Keeps every expert in RAM instead of reading from disk |
| `conversation-cache-dir` | `conversations\...` | Long chats are saved here, **unencrypted**, up to 6 GB per preset, so that they need not be read again. Remove this and `conversation-cache-disk-mib` to turn it off |
