// Developers: which of ggml's functions this program calls, and how often. TIERLM_GGML_CALLS=1 (Windows, ggml in its own files): every call into
// a ggml file is counted, and calls_report prints the ones since the last report. Calls inside ggml's own files, or between them, don't count.
#pragma once
namespace tierlm {
void ggml_calls_start();                                                 // once, first thing in main; nothing without the switch
void ggml_calls_report(const char* what);
}
