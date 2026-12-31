#pragma once
// What tierlm knows about this PC before a model is loaded: its graphics cards, its processor, its cores.
#include <mutex>
#include <string>
#include <vector>


namespace tierlm {
// Sets an environment variable for the whole process (the CUDA runtime reads it too).
void set_process_env(const char* k, const std::string& v);

// A detailed log (for tracking down a problem): more of tierlm's own lines.
void set_detailed_log(bool on);
bool detailed_log();

// Hides the cards this build has no code for (once), before CUDA starts.
void load_backends();

// NVIDIA cards that this build's CUDA engine has no code for (a generation it wasn't built for). Before the CUDA
// engine starts, tierlm hides them from it, so they are left out instead of failing.
struct SkippedGpu { std::string name; int major = 0, minor = 0; };
const std::vector<SkippedGpu>& skipped_cuda_gpus();
std::string cuda_built_for();   // e.g. "7.0, 7.5, 8.6, 8.9, 12.0"; empty when not known

// The bytes of the named graphics card's own memory that this program holds, or -1 where the system doesn't say
// (gpumem.cpp: known on Windows). `gpu_description` as the driver names it ("NVIDIA GeForce RTX 5090").
long long process_vram_bytes(const std::string& gpu_description, long long* budget = nullptr);
// The bytes of RAM this program has now, all of it: weights, buffers, the parts of the model's file held in memory (Task Manager's
// "Working set"). -1 where the system doesn't say.
long long process_ram_bytes();

// Fast cores first (0.9.11, off unless chosen): the CPU engine's threads, one per core, on this processor's fastest
// cores: Intel's P-cores where it has E-cores too, AMD's cores with 3D V-Cache where only some have it (the
// 7950X3D's and 9950X3D's first CCD). Found from what Windows says about each core (its efficiency class) and its
// caches (an L3 cache larger than the others). Empty where all cores are alike (or not on Windows); `what`, if
// given, says in words what was found ("8 V-Cache cores", "6 P-cores").
std::vector<int> fast_cpus(std::string* what = nullptr);
// On: the engine keeps its processor threads on fast_cpus(), one each, when there are as many fast cores as
// threads or more (more threads than fast cores: not kept). TIERLM_CPU_CORES=fast: on from the start.
void set_fast_cores(bool on);
bool fast_cores_on();
// The calling thread, number `i` of `n`, onto its fast core where that's chosen and there are enough of them (else it's left alone).
void keep_on_fast_core(int i, int n);

// The instruction sets of this processor that tierlm uses, e.g. "AVX2 FMA F16C" or "AVX512 AVX512_VNNI ...".
std::string cpu_features();

// What this computer is, for Copy specs (the details people ask for next to a speed result). Any part that can't be
// read is left empty: os "Windows 11 (build 26100)", cpu "AMD Ryzen 9 9950X3D 16-Core Processor", nvidia_driver
// "581.57", cuda_driver "13.0" (the newest CUDA the driver runs), cuda_runtime "12.9" (the CUDA tierlm's engine uses).
struct SystemSpecs { std::string os, cpu, nvidia_driver, cuda_driver, cuda_runtime; };
SystemSpecs system_specs();

// With two models loaded (a chat model and an embedding model), one computes at a time: each step holds this
// lock, so the two take turns between steps instead of competing for the GPU.
std::recursive_mutex& device_mutex();

}
