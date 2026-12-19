#pragma once
// The ggml compute engines ("backends": CPU, CUDA, Vulkan, ...), whether they are built into tierlm or, in release
// builds, shipped as separate files that are loaded when tierlm starts. Release builds include one CPU engine per
// x86 generation (plain x86-64, SSE4.2, AVX, AVX2, AVX-VNNI, AVX-512, Zen 4, AMX...) and ggml loads the best one
// this computer supports; a GPU engine whose driver is missing (CUDA on a PC without an NVIDIA card) is skipped.
#include <mutex>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer_type;

namespace tierlm {
// Sets an environment variable for the whole process (the GPU engines' DLLs read it too).
void set_process_env(const char* k, const std::string& v);

// A detailed log (for tracking down a problem): ggml's debug lines too, and more of tierlm's own.
void set_detailed_log(bool on);
bool detailed_log();

// Loads the engine files next to the program (once; does nothing when the engines are built in).
void load_backends();

// NVIDIA cards that this build's CUDA engine has no code for (a generation it wasn't built for). Before the CUDA
// engine starts, tierlm hides them from it, so they show up (and run) only through Vulkan instead of failing.
struct SkippedGpu { std::string name; int major = 0, minor = 0; };
const std::vector<SkippedGpu>& skipped_cuda_gpus();
std::string cuda_built_for();   // e.g. "7.0, 7.5, 8.6, 8.9, 12.0"; empty when not known

// The bytes of the named graphics card's own memory that this program holds, or -1 where the system doesn't say
// (gpumem.cpp: known on Windows). `gpu_description` as ggml describes the device ("NVIDIA GeForce RTX 5090").
long long process_vram_bytes(const std::string& gpu_description, long long* budget = nullptr);

ggml_backend* cpu_backend_init();
ggml_backend_buffer_type* cpu_buffer_type();
void set_n_threads(ggml_backend* backend, int n_threads, bool may_pin = true);   // for engines that use CPU threads (may_pin false: never kept to the fast cores, see the MoE worker)
void forget_cpu_backend(ggml_backend* backend);             // before freeing a CPU backend that set_n_threads saw

// Fast cores first (0.9.11, off unless chosen): the CPU engine's threads, one per core, on this processor's fastest
// cores: Intel's P-cores where it has E-cores too, AMD's cores with 3D V-Cache where only some have it (the
// 7950X3D's and 9950X3D's first CCD). Found from what Windows says about each core (its efficiency class) and its
// caches (an L3 cache larger than the others). Empty where all cores are alike (or not on Windows); `what`, if
// given, says in words what was found ("8 V-Cache cores", "6 P-cores").
std::vector<int> fast_cpus(std::string* what = nullptr);
// On: set_n_threads keeps a CPU engine's threads on fast_cpus(), one each, when there are as many fast cores as
// threads or more (more threads than fast cores: not kept). TIERLM_CPU_CORES=fast: on from the start.
void set_fast_cores(bool on);
bool fast_cores_on();

// The CPU engine in use and the instruction sets it uses, e.g. "AVX2 FMA F16C" or "AVX512 AVX512_VNNI ...".
std::string cpu_features();

// What this computer is, for Copy specs (the details people ask for next to a speed result). Any part that can't be
// read is left empty: os "Windows 11 (build 26100)", cpu "AMD Ryzen 9 9950X3D 16-Core Processor", nvidia_driver
// "581.57", cuda_driver "13.0" (the newest CUDA the driver runs), cuda_runtime "12.9" (the CUDA tierlm's engine uses).
struct SystemSpecs { std::string os, cpu, nvidia_driver, cuda_driver, cuda_runtime; };
SystemSpecs system_specs();

// With two models loaded (a chat model and an embedding model), one computes at a time: each step holds this
// lock, so the two take turns between steps instead of competing for the GPU.
std::recursive_mutex& device_mutex();

// Testing: adds a tierlm-rpc-server at host:port (or several, comma-separated) as devices (stand-in GPUs).
// False if RPC isn't built.
bool add_rpc_server(const char* endpoints);

}
