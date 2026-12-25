# Building tierlm

tierlm is a CMake project in C++17 with CUDA or HIP kernels. It needs a graphics card toolkit: NVIDIA's CUDA or AMD's ROCm.
cpp-httplib, nlohmann/json and stb_image are single headers in `third_party/`; there is nothing else to fetch.

| Option | Default | What it does |
|---|---|---|
| `-DTIERLM_CUDA=ON` | off | Builds for NVIDIA cards (needs the CUDA toolkit; 12.8 or newer for RTX 50) |
| `-DTIERLM_HIP=ON` | off | Builds for AMD cards (needs ROCm). One of the two is required |
| `-DCMAKE_CUDA_ARCHITECTURES=...` | all in scope | 75 = RTX 20, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50. One is much faster to build |
| `-DTIERLM_PORTABLE=ON` | off | For distribution: runs on every x86-64 processor, static C runtime |
| `-DCMAKE_BUILD_TYPE=Release` | Release | Optimised build. Debug builds are roughly 10x slower |

The first build compiles the kernels for every card generation asked for and takes many minutes; later ones only what changed.

---

## Windows

- **Visual Studio 2022** (Community is fine) with the **Desktop development with C++** workload: the compiler, CMake and Ninja.
- **CUDA toolkit 12.9**.

In a **Developer Command Prompt** for Visual Studio (x64):

```bat
git clone https://github.com/EHTi-Chad/tierlm.git C:\dev\tierlm
cd /d C:\dev\tierlm
cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
build\tierlm-devices.exe
```

`tierlm-devices` should list your card as `CUDA0`.

### Windows pitfalls

- **Debug by accident.** With MSVC, CMake may quietly default to a Debug build. tierlm's CMakeLists sets
  Release when nothing is specified, but if an old `build` folder was configured as Debug, delete it
  (`rmdir /s /q build`) and configure again. `tierlm-devices` prints the build type.
- **Port already in use.** If `http://localhost:8080` shows a different app, another program owns the port.
  Use `--port 8040` (or any free port) and browse to `http://127.0.0.1:<port>`.

---

## Linux and WSL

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
   git clone https://github.com/EHTi-Chad/tierlm.git ~/tierlm
   cd ~/tierlm && cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
   cmake --build build
   ```

   The last line should be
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

**Updating:** `cd ~/tierlm && git pull && cmake --build build`, then start it again.

### Requirements

```bash
sudo apt install -y build-essential cmake git ninja-build
```

For CUDA, install the CUDA toolkit for your GPU. RTX 50-series (Blackwell, SM120) needs **CUDA 12.8 or newer**. The release build (`scripts\package-windows.bat`) covers the RTX 20 to 50 series, and is built and tested with **CUDA 12.8 or 12.9**.

### Build

```bash
cd ~/tierlm
cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON
cmake --build build
```

### WSL notes

- **Work in the Linux file system** (`~/...`), not `/mnt/c/...`. Builds on `/mnt/c` are many times slower.
- **Thread count matters.** On laptops with performance and efficiency cores (and inside a VM like WSL),
  using every core can be dramatically slower, because the threads wait for the slowest one hundreds of
  times per token. tierlm defaults to half the hardware threads; try `-t 4` or `-t 2` if speed is poor.
- **Git can't write to `C:` from WSL** ("chmod ... Operation not permitted"): add this to `/etc/wsl.conf`,
  then run `wsl --shutdown` from PowerShell:

  ```ini
  [automount]
  options = "metadata,uid=1000,gid=1000,umask=022"
  ```

---

## AMD (ROCm)

The same source builds as HIP for RDNA1 to RDNA4 (Radeon RX 5000 to 9000). It has not run on a real card yet.
`TIERLM_Q4X_HIP_ARCHS` picks the targets. Status: `engine/kernels/AMD_STATUS.md`.

**Linux** (ROCm in `/opt/rocm`; `rocminfo` shows the card's gfx name):

```bash
cmake -S . -B build-rocm -G Ninja -DTIERLM_HIP=ON -DTIERLM_Q4X_HIP_ARCHS=gfx1101 -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++
cmake --build build-rocm --target tierlm-server
```

**Windows**: `scripts\build-rocm-engine.bat` (or `scripts\build-rocm-engine.bat gfx1201` for one card), with AMD's HIP SDK
(`HIP_PATH`) or ROCm 10's Python packages (`scripts\install-rocm.bat`, then `TIERLM_ROCM=C:\rocm-sdk`).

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

`scripts\package-windows.bat 0.9.13` builds a portable release for NVIDIA RTX 20 to 50 cards into `build-release` and writes
`dist\tierlm-0.9.13-windows.zip` with its `.sha256`. It runs on every 64-bit Intel or AMD processor: `tierlm-cpu.dll` has code for
each generation and picks the best one. The C runtime and NVIDIA's CUDA runtime are linked in, so users need only their graphics
driver. The build PC needs Visual Studio 2022 and CUDA 12.9.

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

# (these need a card now, and only the families this version runs; most were written for 0.9.12)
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
