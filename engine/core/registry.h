// The family registry (family.h: register_family / make_family). A family registers itself under each GGUF
// architecture name it runs ("general.architecture"); Model::step asks for the loaded model's architecture and keeps
// today's path when nothing is registered. Thread-safe; registering a name twice keeps the first (and says so through
// the return value), so the order static objects start in can't change which family runs.
#pragma once
#include <string>
#include <vector>

#include "tlm/family.h"

namespace tlm {

// true: registered now; false: the name was taken (the earlier family stays) or arch/make is empty.
bool add_family(const char* arch, FamilyMaker make);
// Is any family registered for arch (no family object made).
bool has_family(const std::string& arch);
// The registered names, sorted (for logs and tests).
std::vector<std::string> family_names();

// Registers at static-start time: `static tlm::FamilyEntry reg("qwen4exp", &make_my_family);` in the family's .cpp.
// (A static library drops object files nothing refers to: the family's .cpp must be linked in whole, or referenced.)
struct FamilyEntry {
    FamilyEntry(const char* arch, FamilyMaker make) { add_family(arch, make); }
};

} // namespace tlm
