#!/usr/bin/env bash
# ==================================================================================================================
#  tierlm referee for Linux: builds the "rebuild" branch with CUDA or ROCm and measures the yardsticks this PC runs,
#  with nobody present. The Linux twin of gate.bat: same gate (gate/gate.py), same results files.
#    RTX 2070 Super desktop (Linux Mint):  BACKEND=cuda, Y7 (Qwen4 Q4_K_M, 32K, experts in RAM)
#    AMD tester (16 GB card):              BACKEND=rocm, Y8 (Qwen4 Q4_K_M, 128K, 8-bit context memory; goal 60 tok/s),
#                                          baseline and the TIERLM_ENGINE=2 candidates (candidates.txt "q4x" lines)
#    Y5 (RTX 5080, 128K) and Y6 (RTX 3070 laptop) run here too if those PCs run Linux; else gate.bat with YARDSTICKS.
#  Run:  bash gate.sh            (or: QUICK=1 bash gate.sh   for the short setup check)
#  Results: $REFEREE_HOME/results/latest/gate-results.md (and .json). Every command: the newest results folder.
#  Needs: git, cmake (3.24+), a C++ compiler, ninja or make, Python 3.10+; CUDA 12.8 (BACKEND=cuda) or ROCm (rocm).
#  Every setting below can also be given in the environment (BACKEND=rocm bash gate.sh); the environment wins.
# ==================================================================================================================
set -u

# ---------------------------------------------- SETTINGS ----------------------------------------------------------
#  BACKEND       cuda (NVIDIA) or rocm (AMD): which GPU build
#  REFEREE_HOME  the referee's own folder: this file, the bundle, candidates.txt, the saved reference, the results
#  BUNDLE        the rebuild branch as one file (made by make-bundle.sh); without it, SRC is used as it is
#  SRC           where the rebuild branch is checked out and built (its own folder, never your usual clone)
#  MAIN_CLONE    your usual clone, if any: its copy of ggml is borrowed for the submodule (no download if it has it)
#  CUDA_HOME     the CUDA toolkit: 12.8 (PLAN); 12.9 is used if 12.8 is missing. CUDA_ARCHS: 75 = RTX 20 (this PC)
#  ROCM_PATH     the ROCm install. HIP_ARCHS: the card's gfx name (rocminfo shows it); empty = asked from rocminfo
#  PY            Python (numpy + gguf for the kernel parity fixtures; torch etc. for the family tests)
: "${BACKEND:=cuda}"
: "${REFEREE_HOME:=$HOME/referee}"
: "${BUNDLE:=$REFEREE_HOME/tierlm-rebuild.bundle}"
: "${SRC:=$HOME/tierlm-rebuild}"
: "${MAIN_CLONE:=$HOME/tierlm}"
: "${CUDA_HOME:=/usr/local/cuda-12.8}"
: "${CUDA_ARCHS:=75}"
: "${ROCM_PATH:=/opt/rocm}"
: "${HIP_ARCHS:=}"
#  Q4X           ON: build the new ggml-free Qwen4 step (the TIERLM_ENGINE=2 candidates). CUDA, and ROCm for RDNA3/RDNA4
#                (gfx1100-1102, gfx1200/1201). If it fails to build, the run goes on without it, as gate.bat does.
: "${Q4X:=ON}"
: "${PY:=python3}"

#  The models. Put the exact files here; a setting still holding FILL_IN is looked for under MODELS_ROOT (used only
#  when exactly one file matches: *Qwen4*35B*A3B*Q4_K_M*.gguf, *Qwen4*35B*A3B*UD-Q4_K_XL*.gguf). A split model: its
#  -00001-of- file. A draft (mtp) or DFlash file is found beside the model the way tierlm-server finds it.
#    MODEL_Q4KM   Qwen4-35B-A3B Q4_K_M         (Y6, Y7, Y8)
#    MODEL_Q4KXL  Qwen4-35B-A3B UD-Q4_K_XL     (Y5)
: "${MODELS_ROOT:=$HOME/Models}"
: "${MODEL_Q4KM:=FILL_IN}"
: "${MODEL_Q4KXL:=FILL_IN}"

#  What to run (as gate.bat; README "Settings you may change")
#    YARDSTICKS    empty = by BACKEND: cuda Y7, rocm Y8. Any of Y5 Y6 Y7 Y8 (Y1-Y4 are the 5090's: gate.bat)
#    QUICK         1: one rep, short replies: for checking the setup, not for decisions
#    CPU_REFERENCE 1: the CPU reference (needs free RAM of about the model's size; slow, captured once and kept)
#    FAMILIES      1: the tiny-model tests on this build's GPU (CUDA0 or ROCm0)
#    PARITY        1: the kernel parity tests (referee parity_cpu / parity_gpu, line c's kernels_gpu)
: "${YARDSTICKS:=}"
: "${CANDIDATES_FILE:=$REFEREE_HOME/candidates.txt}"
: "${QUICK:=0}"
: "${REPS:=3}"
: "${REPLY_TOKENS:=1024}"
: "${N_ACC:=256}"
: "${RUN_256K:=0}"
: "${CPU_REFERENCE:=1}"
: "${FAMILIES:=1}"
: "${PARITY:=1}"
: "${RECAPTURE:=0}"
: "${GOAL_Y8_REPLY:=60}"
# ------------------------------------------------------------------------------------------------------------------

[ "${1:-}" = "quick" ] && QUICK=1
if [ -z "$YARDSTICKS" ]; then
    case "$BACKEND" in cuda) YARDSTICKS="Y7" ;; rocm) YARDSTICKS="Y8" ;; esac
fi
STAMP=$(date +%Y-%m-%d_%H%M%S)
mkdir -p "$REFEREE_HOME/results" || { echo "STOP: can't make $REFEREE_HOME/results"; exit 1; }
LOG="$REFEREE_HOME/results/gate-sh-$STAMP.log"
PARITY_OUT="$REFEREE_HOME/results/parity-$STAMP"
say() { echo "$*"; echo "$*" >>"$LOG"; }
stop() { say "STOP: $*"; exit 1; }
say "tierlm referee $STAMP ($BACKEND, $YARDSTICKS): log in $LOG"

# ---- paths: absolute, and SRC never the usual clone ----
abspath() { (cd "$(dirname "$1")" 2>/dev/null && echo "$(pwd -P)/$(basename "$1")") || echo "$1"; }
SRC=$(abspath "$SRC"); REFEREE_HOME=$(abspath "$REFEREE_HOME"); MAIN_CLONE=$(abspath "$MAIN_CLONE")
case "$SRC/" in "$MAIN_CLONE"/*) stop "SRC ($SRC) is your usual clone or inside it; give the referee its own folder." ;; esac
case "$BACKEND" in cuda|rocm) ;; *) stop "BACKEND must be cuda or rocm, not '$BACKEND'." ;; esac

# ---- tools ----
command -v git >/dev/null || stop "git is not installed."
command -v cmake >/dev/null || stop "cmake is not installed."
"$PY" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null || stop "Python 3.10+ not found (PY=$PY)."
say "Python: $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
if command -v ninja >/dev/null; then GEN=(-G Ninja); else GEN=(); fi
JOBS=$(nproc 2>/dev/null || echo 4)

# ---- the source: the rebuild branch from the bundle into SRC ----
if [ -f "$BUNDLE" ]; then
    if [ -d "$SRC/.git" ]; then
        [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || stop "$SRC has uncommitted changes; the referee will not overwrite them."
        say "Updating $SRC from the bundle"
        git -C "$SRC" fetch "$BUNDLE" "+refs/heads/rebuild:refs/remotes/bundle/rebuild" >>"$LOG" 2>&1 || stop "could not fetch from $BUNDLE (see $LOG)."
        git -C "$SRC" checkout --detach refs/remotes/bundle/rebuild >>"$LOG" 2>&1 || stop "could not check out the bundle's rebuild (see $LOG)."
    else
        say "Cloning the rebuild branch from the bundle into $SRC"
        git clone --branch rebuild "$BUNDLE" "$SRC" >>"$LOG" 2>&1 || stop "could not clone $BUNDLE (see $LOG)."
    fi
elif [ -d "$SRC/.git" ]; then
    say "No bundle at $BUNDLE: building $SRC as it is"
else
    stop "no bundle at $BUNDLE and no checkout in $SRC (README, 'Getting the code onto the PC')."
fi
git -C "$SRC" submodule init >>"$LOG" 2>&1
[ -d "$MAIN_CLONE/.git/modules/third_party/ggml" ] && git -C "$SRC" config submodule.third_party/ggml.url "$MAIN_CLONE/.git/modules/third_party/ggml"
if ! git -C "$SRC" submodule update >>"$LOG" 2>&1; then
    say "The ggml commit is not in $MAIN_CLONE: fetching it from GitHub"
    git -C "$SRC/third_party/ggml" fetch https://github.com/EHTi-Chad/ggml.git >>"$LOG" 2>&1
    git -C "$SRC" submodule update >>"$LOG" 2>&1 || stop "could not check out third_party/ggml (see $LOG)."
fi
say "Source: $(git -C "$SRC" log -1 --oneline)"

# ---- the toolkit ----
if [ "$BACKEND" = cuda ]; then
    if [ ! -x "$CUDA_HOME/bin/nvcc" ] && [ -x /usr/local/cuda-12.9/bin/nvcc ]; then
        say "CUDA at $CUDA_HOME not found: building with CUDA 12.9 instead."
        CUDA_HOME=/usr/local/cuda-12.9
    fi
    [ -x "$CUDA_HOME/bin/nvcc" ] || stop "nvcc not found in $CUDA_HOME/bin. Install CUDA 12.8 or set CUDA_HOME."
    export PATH="$CUDA_HOME/bin:$PATH"
    say "CUDA: $("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p') at $CUDA_HOME, architectures $CUDA_ARCHS"
    BUILD_DIR="$SRC/build-gate-cu$(basename "$CUDA_HOME" | sed 's/^cuda-//')"
    GPU_FLAGS=(-DTIERLM_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" "-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc" "-DCUDAToolkit_ROOT=$CUDA_HOME")
else
    [ -x "$ROCM_PATH/bin/hipcc" ] || [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ] || stop "ROCm not found at $ROCM_PATH. Install it or set ROCM_PATH."
    if [ -z "$HIP_ARCHS" ] && command -v rocminfo >/dev/null; then
        HIP_ARCHS=$(rocminfo 2>/dev/null | grep -o 'gfx1[0-9a-f]*' | sort -u | paste -sd';' -)
    fi
    [ -n "$HIP_ARCHS" ] || stop "no AMD card found by rocminfo; set HIP_ARCHS (e.g. gfx1101 for an RX 7800 XT, gfx1201 for an RX 9070)."
    export PATH="$ROCM_PATH/bin:$PATH"
    say "ROCm: $(cat "$ROCM_PATH/.info/version" 2>/dev/null || echo '?') at $ROCM_PATH, targets $HIP_ARCHS"
    BUILD_DIR="$SRC/build-gate-rocm"
    GPU_FLAGS=(-DGGML_HIP=ON "-DAMDGPU_TARGETS=$HIP_ARCHS" "-DGPU_TARGETS=$HIP_ARCHS" "-DCMAKE_HIP_ARCHITECTURES=$HIP_ARCHS"
               "-DCMAKE_PREFIX_PATH=$ROCM_PATH" "-DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++")
    # the new step only for the card's own RDNA3/RDNA4 target (a faster build); another card: built without it
    Q4X_ARCHS=$(echo "$HIP_ARCHS" | tr ';' '\n' | grep -x -E 'gfx110[012]|gfx120[01]' | paste -sd';' -)
    if [ "$Q4X" = ON ] && [ -z "$Q4X_ARCHS" ]; then
        say "The new Qwen4 step covers RDNA3/RDNA4 (gfx1100-1102, gfx1200/1201), not $HIP_ARCHS: building without it."
        Q4X=OFF
    fi
    [ -n "$Q4X_ARCHS" ] && GPU_FLAGS+=("-DTIERLM_Q4X_HIP_ARCHS=$Q4X_ARCHS")
fi

# ---- build ----
say "Building tierlm in $BUILD_DIR (the first build takes 10-40 minutes)"
build_main() {
    cmake -S "$SRC" -B "$BUILD_DIR" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release "${GPU_FLAGS[@]}" "-DTIERLM_Q4X_ENGINE=$Q4X" >>"$LOG" 2>&1 &&
    cmake --build "$BUILD_DIR" -j "$JOBS" --target tierlm-logits tierlm-run tierlm-chat-check tierlm-tok-test tierlm-devices >>"$LOG" 2>&1
}
if ! build_main; then
    [ "$Q4X" = ON ] || stop "the build failed. The end of $LOG says why."
    say "The build with the new Qwen4 step failed: building again without it (the q4x candidates will run the old engine). See the log."
    Q4X=OFF
    build_main || stop "the build failed. The end of $LOG says why."
fi
say "New Qwen4 step (TIERLM_ENGINE=2): $([ "$Q4X" = ON ] && echo "built${Q4X_ARCHS:+ for $Q4X_ARCHS}" || echo "not built: q4x candidates run the old engine")"
# The tiny-model tests (FAMILIES=1) also run tierlm-embed, tierlm-vision and tierlm-dflash-check: built apart, so a
# failure there fails only those tests (families.py says "not built"), not the gate.
[ "$FAMILIES" = 1 ] && { cmake --build "$BUILD_DIR" -j "$JOBS" --target tierlm-embed tierlm-vision tierlm-dflash-check >>"$LOG" 2>&1 || true; }
"$BUILD_DIR/tierlm-devices" >>"$LOG" 2>&1
say "Build done"

# ---- kernel parity (optional; failures are reported, they don't stop the gate) ----
if [ "$PARITY" = 1 ]; then
    mkdir -p "$PARITY_OUT"
    say "Kernel parity: building and running"
    "$PY" -I "$SRC/engine/kernels/tests/gen_fixtures.py" "$PARITY_OUT/fixtures" >"$PARITY_OUT/fixtures.txt" 2>&1
    PDIR="$SRC/build-parity-$BACKEND"
    if [ "$BACKEND" = cuda ]; then
        PFLAGS=(-DTLM_PARITY_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" "-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc")
    else
        PFLAGS=(-DTLM_PARITY_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=$HIP_ARCHS" "-DCMAKE_PREFIX_PATH=$ROCM_PATH" "-DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++")
    fi
    { cmake -S "$SRC/rebuild/referee/parity" -B "$PDIR" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release "-DPython3_EXECUTABLE=$(command -v "$PY")" "${PFLAGS[@]}" &&
      cmake --build "$PDIR" -j "$JOBS" --target parity_cpu parity_gpu; } >"$PARITY_OUT/build.txt" 2>&1
    for t in parity_cpu parity_gpu; do
        if [ -x "$PDIR/$t" ]; then "$PDIR/$t" "$PARITY_OUT/fixtures" >"$PARITY_OUT/${t/_/-}.txt" 2>&1
        else echo "$t did not build: see build.txt" >"$PARITY_OUT/${t/_/-}.txt"; fi
    done
    # line c's first GPU job (engine/kernels/tests/kernels_gpu.cu): window product, activation quantizer, tile MMA
    KDIR="$SRC/build-kernels-$BACKEND"
    mkdir -p "$KDIR"
    if [ "$BACKEND" = cuda ]; then
        make -C "$SRC/engine/kernels" gpu-test "NVCC=$CUDA_HOME/bin/nvcc" "B=$KDIR" "FIX=$PARITY_OUT/fixtures" "PY=$PY" >"$PARITY_OUT/kernels-build.txt" 2>&1
    else
        HIPCC="$ROCM_PATH/bin/hipcc"
        ARCH_FLAGS=(); IFS=';' read -ra AS <<<"$HIP_ARCHS"; for a in "${AS[@]}"; do ARCH_FLAGS+=("--offload-arch=$a"); done
        "$HIPCC" -x hip -std=c++17 -O3 -DTLM_HIP -I"$SRC/engine" "${ARCH_FLAGS[@]}" "$SRC/engine/kernels/tests/kernels_gpu.cu" -o "$KDIR/kernels_gpu" \
            >"$PARITY_OUT/kernels-build.txt" 2>&1
        # ROCm's own compiler on every kernel, the sampler and the qwen4exp step, for this card: registers, scratch,
        # occupancy (engine/kernels/AMD_STATUS.md asks for these from a real ROCm)
        if [ -n "${Q4X_ARCHS:-}" ]; then
            make -C "$SRC/engine/kernels" check-rocm "B=$KDIR" "HIPCLANG=$ROCM_PATH/lib/llvm/bin/clang++" "ROCM_PATH=$ROCM_PATH" \
                "HIP_ARCHS=${Q4X_ARCHS//;/ }" >"$PARITY_OUT/rocm-kernels.txt" 2>&1 || echo "check-rocm failed: see above" >>"$PARITY_OUT/rocm-kernels.txt"
        fi
    fi
    if [ -x "$KDIR/kernels_gpu" ]; then "$KDIR/kernels_gpu" "$PARITY_OUT/fixtures" >"$PARITY_OUT/kernels-gpu.txt" 2>&1
    else echo "kernels_gpu did not build: see kernels-build.txt" >"$PARITY_OUT/kernels-gpu.txt"; fi
fi

# ---- the gate itself ----
[ -f "$CANDIDATES_FILE" ] || cp "$SRC/rebuild/referee/candidates.txt" "$CANDIDATES_FILE"
export GATE_BIN="$BUILD_DIR" GATE_SRC="$SRC" RESULTS_DIR="$REFEREE_HOME/results" REF_DIR="$REFEREE_HOME/reference"
export REFEREE_HOME CANDIDATES_FILE MODELS_ROOT MODEL_Q4KM MODEL_Q4KXL YARDSTICKS QUICK RECAPTURE CPU_REFERENCE FAMILIES
export RUN_256K PARITY_OUT GOAL_Y8_REPLY
if [ "$QUICK" != 1 ]; then export REPS REPLY_TOKENS N_ACC; fi
say "Measuring now ($YARDSTICKS). Close other GPU programs. A short check: QUICK=1 bash gate.sh"
"$PY" -I "$SRC/rebuild/referee/gate/gate.py" --bin "$BUILD_DIR" --src "$SRC" --home "$REFEREE_HOME"
RC=$?
say "gate.py finished with code $RC. Results: $REFEREE_HOME/results/latest/gate-results.md"
exit $RC
