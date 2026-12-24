# Building tierlm

tierlm is a CMake project in C++17. ggml is included as a git submodule; cpp-httplib and nlohmann/json are
single headers in `third_party/`. Every build includes the CPU backend; GPU backends are switched on with
CMake options.

| Option | Default | What it adds |
|---|---|---|
| `-DTIERLM_VULKAN=ON` | off | Vulkan backend: Intel Arc, AMD and NVIDIA GPUs (needs the Vulkan SDK) |
| `-DTIERLM_CUDA=ON` | off | CUDA backend: NVIDIA GPUs (needs the CUDA toolkit) |
| `-DCMAKE_BUILD_TYPE=Release` | Release | Optimised build. Debug builds are roughly 10× slower |
| `-DTIERLM_PORTABLE=ON` | off | Binaries for distribution: ggml's engines as separate files, with one CPU engine per x86 generation (x86-64, SSE4.2, AVX, AVX2, AVX-VNNI, AVX-512, Zen 4, AMX...) of which the best is loaded at start-up; static MSVC runtime |

Get the source with the submodule:

```bash
git clone --recurse-submodules https://github.com/EHTi-Chad/tierlm.git
# or, in an existing clone:
git submodule update --init
```

The first build compiles ggml, and with Vulkan, several hundred GPU shaders. Expect a few minutes; later
builds only recompile what changed.

---

## Windows (Vulkan, recommended for Intel Arc)

### Requirements

- **Visual Studio 2022 or 2026** (Community is fine) with the **Desktop development with C++** workload. This
  provides the MSVC compiler, CMake and Ninja.
- **Vulkan SDK** from https://vulkan.lunarg.com (installs to `C:\VulkanSDK\<version>` and sets `VULKAN_SDK`).
- An up-to-date GPU driver.

### Build

Open a **Developer Command Prompt** for Visual Studio. If PowerShell blocks scripts on your machine, start it
from PowerShell like this instead:

```powershell
cmd /k "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64
```

(Use `...\2022\...` for Visual Studio 2022.) Then:

```bat
cd /d C:\dev\tierlm
cmake -S . -B build -G Ninja -DTIERLM_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\tierlm-devices.exe
```

`tierlm-devices` should list your GPU as `Vulkan0` and end with `build type: Release`.

### Windows pitfalls

- **Debug by accident.** With MSVC, CMake may quietly default to a Debug build. tierlm's CMakeLists sets
  Release when nothing is specified, but if an old `build` folder was configured as Debug, delete it
  (`rmdir /s /q build`) and configure again. `tierlm-devices` prints the build type.
- **Vulkan finds no driver (`ERROR_INCOMPATIBLE_DRIVER`, "Found no drivers").** Check for leftover
  environment variables that force a specific driver file:

  ```bat
  set | findstr /i "VK_"
  ```

  If `VK_ICD_FILENAMES` or `VK_DRIVER_FILES` point at a driver folder, they may be stale after a driver
  update. Clearing them fixed this on a Lunar Lake laptop:

  ```bat
  reg delete HKCU\Environment /v VK_ICD_FILENAMES /f
  reg delete HKCU\Environment /v VK_DRIVER_FILES /f
  ```

  Then sign out and back in, or clear them in the current window with `set VK_ICD_FILENAMES=`. The Vulkan
  loader ignores these variables in elevated (admin) processes, so if Vulkan works as administrator but not as
  a normal user, this is the likely cause. `set VK_LOADER_DEBUG=error,warn` makes the loader explain what it
  is doing.
- **First GPU run is slow.** The driver compiles GPU pipelines on first use and caches them; the second run
  starts immediately.
- **Port already in use.** If `http://localhost:8080` shows a different app, another program owns the port.
  Use `--port 8040` (or any free port) and browse to `http://127.0.0.1:<port>`.

---

## Linux and WSL (CPU, Vulkan or CUDA)

### Step by step: Ubuntu 24.04 or Linux Mint 22 with an NVIDIA card

Tried from scratch on Linux Mint 22.3 (Ubuntu 24.04 underneath) with an RTX 2070 Super (8 GB), an i9-9900K and
32 GB of RAM, NVIDIA driver 580. Each step in a Terminal (Ctrl+Alt+T).

1. **See what's there.** `nvidia-smi` must show your card and a driver (any recent one; it says which CUDA it
   supports, 13.0 for driver 580). If it doesn't, install the driver first (Mint: Driver Manager).

   ```bash
   nvidia-smi; gcc --version | head -1; cmake --version | head -1; git --version; nvcc --version | tail -2
   ```

2. **The build tools.**

   ```bash
   sudo apt update && sudo apt install -y build-essential cmake git ninja-build
   ```

3. **The CUDA toolkit, from NVIDIA** (the toolkit only: the driver is left as it is). Ubuntu's own
   `nvidia-cuda-toolkit` is CUDA 12.0, too old for the gcc 13 that Ubuntu 24.04 has. CUDA 13 builds for RTX 20
   (Turing) cards and newer; for a Tesla V100 or older, install `cuda-toolkit-12-9` instead.

   ```bash
   cd ~ && wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt update && sudo apt install -y cuda-toolkit-13-0
   ```

4. **Get tierlm and build it** (10 to 20 minutes). `CMAKE_CUDA_ARCHITECTURES` is your card's generation, which
   makes the build much shorter: 75 for RTX 20, 86 for RTX 30, 89 for RTX 40, 120 for RTX 50 (leave it out to
   build for all of them). If Anaconda shows `(base)` in the prompt, `conda deactivate` first: its compilers can
   get in the way.

   ```bash
   export PATH=/usr/local/cuda-13.0/bin:$PATH
   git clone --recursive https://github.com/EHTi-Chad/tierlm.git ~/tierlm
   cd ~/tierlm && cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
   cmake --build build
   ```

   Warnings about `ggml_mul_mat_set_prec` being deprecated are harmless; the last line should be
   `Linking CXX executable tierlm-server`.

5. **Free the graphics card.** Other AI apps keep models in VRAM. `nvidia-smi` lists what's using it; Ollama,
   for one, holds its last model for minutes. To stop it and keep it from starting with the PC:

   ```bash
   sudo systemctl disable --now ollama
   ```

   (`sudo systemctl enable --now ollama` to have it back.)

6. **Start tierlm** from its folder (it finds its page in `web/` and keeps models in `models/` there), then open
   **http://127.0.0.1:8080** in your browser. Leave the Terminal open: Ctrl+C stops tierlm. `--port 8040` uses
   the same address as the Windows download.

   ```bash
   mkdir -p ~/tierlm/models && cd ~/tierlm && ./build/tierlm-server
   ```

7. **Get a model** with **Get models** on the setup screen, then **Find the fastest settings**. On the PC above,
   Qwen3.6-35B-A3B UD-IQ3_XXS (13.2 GB) at 32K context measured 61.3 tok/s with the VRAM experts following the
   conversation and 8 CPU threads, and wrote a 3,388-token C++ class at 45.9 tok/s.

**Updating:** `cd ~/tierlm && git pull && git submodule update && cmake --build build`, then start it again.

### Requirements

```bash
sudo apt install -y build-essential cmake git ninja-build
# Vulkan backend:
sudo apt install -y libvulkan-dev glslc
```

For CUDA, install the CUDA toolkit for your GPU. RTX 50-series (Blackwell, SM120) needs **CUDA 12.8 or newer**. The release build (`scripts\package-windows.bat`) covers the RTX 20 to 50 series, with the new engine (`-DTIERLM_Q4X_ENGINE=ON`), and is built and tested with **CUDA 12.8 or 12.9**.

### Build

```bash
cd ~/tierlm
cmake -S . -B build -G Ninja                       # CPU only
cmake -S . -B build -G Ninja -DTIERLM_VULKAN=ON    # or Vulkan
cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON      # or CUDA
cmake --build build
```

### WSL notes

- **Work in the Linux file system** (`~/...`), not `/mnt/c/...`. Builds on `/mnt/c` are many times slower.
- **WSL cannot see an Intel NPU**, and Vulkan inside WSL goes through a DirectX translation layer. For Intel
  Arc, build natively on Windows instead.
- **Thread count matters.** On laptops with performance and efficiency cores (and inside a VM like WSL),
  using every core can be dramatically slower, because ggml's threads wait for the slowest one hundreds of
  times per token. tierlm defaults to half the hardware threads; try `-t 4` or `-t 2` if speed is poor.
- **Git can't write to `C:` from WSL** ("chmod ... Operation not permitted"): add this to `/etc/wsl.conf`,
  then run `wsl --shutdown` from PowerShell:

  ```ini
  [automount]
  options = "metadata,uid=1000,gid=1000,umask=022"
  ```

---

## AMD (ROCm) with the new Qwen4 step

The new ggml-free Qwen4 step (`engine/families/qwen4exp`, `TIERLM_ENGINE=2` at run time) builds for AMD Radeon RX
7700/7800/7900 (RDNA3: gfx1100, gfx1101, gfx1102) and RX 9060/9070 (RDNA4: gfx1200, gfx1201) from the same source as
the CUDA one. It goes into a ROCm build of tierlm, that is one where ggml's AMD engine is in the same build
(`-DGGML_HIP=ON`), with `-DTIERLM_Q4X_ENGINE=ON`. Without both, nothing changes: a CPU, Vulkan or CUDA build's targets
are exactly as before. It is built wave32 with f32 denormals kept and without fast-math (the GPU sampler needs the
denormals). `TIERLM_Q4X_HIP_ARCHS` picks its targets (default all five); ggml's own engine keeps `AMDGPU_TARGETS`.
Status, what falls back and what still has to be measured on a card: `engine/kernels/AMD_STATUS.md`.

**Linux** (the latest ROCm in `/opt/rocm`; `rocminfo` shows the card's gfx name):

```bash
cmake -S . -B build-rocm -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DTIERLM_Q4X_ENGINE=ON \
  -DAMDGPU_TARGETS=gfx1101 -DGPU_TARGETS=gfx1101 -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DTIERLM_Q4X_HIP_ARCHS=gfx1101 \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++
cmake --build build-rocm --target tierlm-server tierlm-run tierlm-logits
TIERLM_ENGINE=2 ./build-rocm/tierlm-run ...          # unset, 0 or 1: the old engine
```

The referee does the same for the AMD tester: `BACKEND=rocm bash rebuild/referee/gate.sh` builds with the new step for
the card's target (or without it if it fails or the card isn't RDNA3/RDNA4), then measures Y8 (Qwen4 Q4_K_M, 128K,
8-bit context memory) for the baseline and the `TIERLM_ENGINE=2` candidates in `candidates.txt`, with the usual results
files. With `PARITY=1` it also runs the kernel parity on the card and ROCm's register / occupancy report
(`parity-*/rocm-kernels.txt`).

**Windows**: `scripts\build-rocm-engine.bat` (or `scripts\build-rocm-engine.bat gfx1201` for one card) builds the
same into `build-rocm-engine` with AMD's HIP SDK (`HIP_PATH`, set by its installer) or ROCm 10's Python packages
(`TIERLM_ROCM`, see the ROCm release above). It is one build tree with ggml's AMD engine built in, for testing; the
release zip (`package-windows.bat VERSION rocm`) builds `ggml-hip.dll` on its own and doesn't carry the new step yet.

**A Windows zip for an AMD tester**: `scripts\package-preview-amd.bat 0.9.13-preview1`, with ROCm 10's Python packages in
`C:\rocm-sdk` (or `TIERLM_ROCM`). It is a portable build for the RX 9070 family (gfx1201; `TIERLM_ROCM_TARGETS` for others)
with AMD's runtime, Microsoft's C++ runtime, one start file and the test's steps. `scripts\package-preview.bat` makes the
NVIDIA one: run both from the same commit.

**Without a card or ROCm** (compile checks): in `engine/kernels`, `make check-hip` compiles every kernel for the five
targets with clang and a HIP shim; `make check-rocm` does it against real HIP headers and device libraries (ROCm, or
Ubuntu 24.04's `hipcc` + `libamdhip64-dev` with clang 18 and `tools/gfx12_isa_bc.sh` for RDNA4), including the whole
Qwen4 step, and prints VGPRs, SGPRs, scratch and occupancy per kernel. The CMake project there has the same as
`-DTLM_KERNELS_HIP=ON` (plus `kernels_gpu_hip`, the parity test on a card).

## Making a Windows release

`scripts\package-windows.bat` builds a portable release and zips it. Portable builds (`-DTIERLM_PORTABLE=ON`) run on
every 64-bit Intel or AMD CPU: ggml's engines are separate `ggml*.dll` files next to the programs, with a CPU engine
for each x86 generation; when tierlm starts, ggml loads the best one the processor supports (AVX-512 on a Ryzen 9000,
AVX2 on most PCs from 2015 on, plain x86-64 on anything older) and any GPU engine whose driver is present. The C
runtime is linked in, so users don't need the Visual C++ redistributable. From a Developer Command Prompt in the
project folder:

```bat
scripts\package-windows.bat 0.6.0 both
```

It makes two downloads. **`tierlm-0.6.0-windows.zip`** has both GPU engines, CUDA (for NVIDIA RTX 20/30/40/50)
and Vulkan (Intel, AMD, older NVIDIA), and tierlm picks one at start-up; it runs on every PC.
**`tierlm-0.6.0-windows-lite.zip`** (`lite` on its own) is Vulkan only, about 20 MB. Leave out the second word
to make just the full one. The build machine needs the CUDA toolkit 12.8 or newer
(for RTX 50-series) and the Vulkan SDK. NVIDIA's redistributable runtime DLLs (`cudart`, `cuBLAS`, `cuBLASLt`,
about 700 MB unzipped) are bundled, so users only need an up-to-date graphics driver. NVIDIA's driver DLL
(`nvcuda.dll`) is delay-loaded, so the same program starts on PCs without an NVIDIA card. Without the CUDA toolkit, make
only the `lite` one. They build into `build-release` and `build-release-vulkan`, then write
`dist\tierlm-0.6.0-windows.zip` and `dist\tierlm-0.6.0-windows-lite.zip` (the tools, `web\`, `start-tierlm.bat`, an empty `models\` folder,
the docs and all licences) plus a `.sha256` checksum.

**The ROCm build (0.9.12):** `scripts\package-windows.bat 0.9.12 rocm` makes **`tierlm-0.9.12-windows-rocm.zip`**: Vulkan
and the CPU engines as in the lite one, plus ggml's AMD engine (`ggml-hip.dll`, ggml's CUDA code compiled with AMD's
ROCm, with machine code for RDNA2, RDNA3, RDNA3.5 and RDNA4: Radeon RX 6000, 7000, 9000 and Ryzen AI Max) and AMD's
runtime, so users need only a recent Adrenalin driver. The card shows up as `ROCm0` (and `Vulkan0`); other GPUs use
Vulkan. It needs ROCm 10 from AMD's Python packages with the GPU kernel package of each card family:
`scripts\install-rocm.bat` installs them into `C:\rocm-sdk` (6 to 10 GB), then `set TIERLM_ROCM=C:\rocm-sdk`. The AMD
engine is built on its own with ROCm's clang from `third_party\ggml` into `build-release-hip`; AMD's maths libraries
go in a `rocm` folder that the start files put on `PATH` (`scripts\collect-rocm.ps1`). `TIERLM_ROCM_TARGETS` sets the
card families (gfx names). The test builds on GitHub make it too.

Publish them on a GitHub release, for example from WSL:

```bash
gh release create v0.6.0 /mnt/c/dev/tierlm/dist/tierlm-0.6.0-windows-*.zip* --title "tierlm 0.6.0" --notes "..."
```

---

## Running the tests

The tests compare tierlm against independent references. They need a small Python environment; it is only
for testing and is not part of the engine.

```bash
python3 -m venv ~/tierlm-oracle
~/tierlm-oracle/bin/pip install tokenizers huggingface_hub gguf numpy

# Model math for every architecture (no real model needed: builds tiny random models)
~/tierlm-oracle/bin/python tests/tiny_models.py build/tierlm-logits

# The hybrid Qwen3.5 / 3.8 architecture (Gated DeltaNet), against a NumPy version of Hugging Face's model
~/tierlm-oracle/bin/python tests/tiny_qwen35.py build/tierlm-logits
~/tierlm-oracle/bin/python tests/tiny_deepseek.py build/tierlm-logits     # DeepSeek / Kimi, against transformers' own code
~/tierlm-oracle/bin/python tests/tiny_nemotron.py build/tierlm-logits     # Nemotron 3.5: Mamba-2, LatentMoE, attention
~/tierlm-oracle/bin/python tests/tiny_inkling2.py build/tierlm-logits     # Inkling 2, against transformers' own code (needs torch and a transformers that has Inkling 2)
~/tierlm-oracle/bin/python tests/glm_chat_test.py build/tierlm-chat-check  # GLM's chat format and tool calls, against its templates

# Tokenizers, without any model: trains small BPE and SentencePiece tokenizers and compares
~/tierlm-oracle/bin/pip install sentencepiece
~/tierlm-oracle/bin/python tests/trained_tokenizers.py build/tierlm-tok-test

# Tokenizers of real models against their official Hugging Face tokenizers
~/tierlm-oracle/bin/python tests/check_real_models.py build/tierlm-tok-test ~/models/Qwen3-0.6B-Q8_0.gguf=Qwen/Qwen3-0.6B

# OLMoE tokenizer (reference IDs are already in tests/tok_cases.txt)
./build/tierlm-tok-test ~/models/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf tests/tok_cases.txt
```

To test splitting a model between a GPU and RAM on a machine without a GPU, build with ggml's RPC backend; a
local `tierlm-rpc-server` then stands in for a GPU, and every architecture is checked at 10 different splits:

```bash
cmake -S . -B build-rpc -G Ninja -DGGML_RPC=ON && cmake --build build-rpc
./build-rpc/tierlm-rpc-server 127.0.0.1:50052 &
TIERLM_RPC=127.0.0.1:50052 ~/tierlm-oracle/bin/python tests/tiny_models.py build-rpc/tierlm-logits
```

`tiny_qwen35.py`, `tiny_nemotron.py` and `tiny_inkling2.py` take `TIERLM_RPC` the same way.

`tiny_models.py` and `tiny_qwen35.py` run two passes per architecture: **exact**, on the CPU with an f32 KV cache,
must match the NumPy reference to about 1e-5; **normal**, with the usual settings on the default device (your GPU
if you have one), must agree within GPU rounding (up to a few %, from the f16 KV cache, f16 flash attention, and the
TF32 tensor-core matrix multiplies CUDA uses for small batches on RTX 30-series and newer) and pick the same top
token. Real bugs show up as errors of 100% or more. Each test prints `PASS` when everything is right.

`scripts\diag-qwen35.bat` and `scripts\diag-qwen35b.bat` show how a GPU difference was tracked down: they move one
operation type at a time to the CPU (`TIERLM_CPU_OPS`) and show which one changes the result.

To regenerate the tokenizer cases or the Unicode tables (only needed when changing them):

```bash
~/tierlm-oracle/bin/python tests/ref_tokenize.py      # writes tests/tok_cases.jsonl
~/tierlm-oracle/bin/python -c "import json; o=open('tests/tok_cases.txt','w'); [o.write(json.loads(l)['text'].encode().hex()+'\t'+' '.join(map(str,json.loads(l)['ids']))+'\n') for l in open('tests/tok_cases.jsonl',encoding='utf-8')]"
~/tierlm-oracle/bin/python tests/gen_unicode.py       # writes src/unicode_tables.h
```
