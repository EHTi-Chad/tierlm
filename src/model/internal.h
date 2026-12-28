// src/model/internal.h: helpers shared by more than one of src/model/*.cpp. Only those files include it.
#pragma once
#include "model.h"
#include <cstring>

// A card of the engine's: NVIDIA ("CUDA0") or AMD ("ROCm0")
static inline bool cuda_like(const char* name) {
    return name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0);
}
