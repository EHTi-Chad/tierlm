// tierlm-devices: lists the graphics cards and the processor tierlm can use.
#include "backends.h"
#include "tmem.h"
#include <cstdio>
#include <exception>
#ifndef TIERLM_VERSION
#define TIERLM_VERSION "dev"
#endif
using namespace tierlm;

int main() {
    std::printf("tierlm %s\n", TIERLM_VERSION);
    load_backends();
    if (!cuda_built_for().empty()) std::printf("built for NVIDIA cards of compute capability %s (and newer)\n", cuda_built_for().c_str());
    for (const auto& g : skipped_cuda_gpus())
        std::printf("NOTE: %s (compute capability %d.%d) isn't covered by this build, so it isn't used.\n", g.name.c_str(), g.major, g.minor);
    try { std::printf("processor code: %s\n", cpu_features().c_str()); } catch (const std::exception& e) { std::printf("%s\n", e.what()); }
    std::printf("\nDevices:\n");
    for (size_t i = 0; i < tmem::dev_count(); ++i) {
        Device* d = tmem::dev_get(i);
        size_t free = 0, total = 0;
        tmem::dev_memory(d, &free, &total);
        const DevType t = tmem::dev_type(d);
        std::printf("  %-10s %-15s %s  (%.1f of %.1f GiB free)\n", tmem::dev_name(d), t == DevType::Cpu ? "processor" : t == DevType::Gpu ? "graphics card" : "shares RAM",
                    tmem::dev_about(d), free / 1073741824.0, total / 1073741824.0);
    }
    return 0;
}
