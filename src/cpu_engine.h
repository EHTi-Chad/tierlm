#pragma once
// tierlm's processor engine (cpu_engine.cpp), in one library for every x86-64 processor: tierlm-cpu.dll. This gives its
// device, "CPU", to the graph code. backends.cpp registers it; TIERLM_OWN_CPU=0 uses ggml's files instead, where they are.
struct ggml_backend_reg;
extern "C"
#if defined(_WIN32) && !defined(TIERLM_CPU_STATIC)         // (one-program builds have it linked in)
#ifdef TIERLM_CPU_BUILD
__declspec(dllexport)
#else
__declspec(dllimport)
#endif
#endif
ggml_backend_reg* tierlm_cpu_reg();
