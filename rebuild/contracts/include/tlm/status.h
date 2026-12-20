// tierlm engine contracts: the result of a call that can fail.
// Draft (Agent B, compartment 1). Plain C++17, no GPU headers, no ggml.
#pragma once
#include <string>
#include <utility>

namespace tlm {

enum class Code {
    Ok = 0,
    NotSupported,   // this family / card / layout can't do it: the caller falls back (rule 6: the old path stays)
    OutOfMemory,    // a reservation or a mapping failed
    BadFile,        // the GGUF says something that can't be right
    DeviceError,    // a GPU call failed; the message says which
};

struct Status {
    Code code = Code::Ok;
    std::string why;                // plain words, for the log and the page
    bool ok() const { return code == Code::Ok; }
    static Status good() { return {}; }
    static Status no(Code c, std::string w) { return {c, std::move(w)}; }
};

} // namespace tlm
