// src/model/mtp.cpp: the MTP draft block (multi-token prediction). At position p it reads the token at p and the model's final hidden state at
// p - 1, and predicts the token at p + 1; its own hidden state can stand in for the model's, to guess several tokens ahead. The engine runs it.
#include "model.h"
#include "backends.h"
#include <stdexcept>

namespace tierlm {

std::vector<float> Model::mtp_eval(const int32_t* ids, const float* h, int n_tok, int pos0, int n_threads, std::vector<float>* h_out,
                                   MtpOut want, MtpPick* pick) {
    (void)n_threads;
    if (!mtp_) throw std::runtime_error("this model has no MTP draft block loaded");
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    std::vector<float> lg;
    if (!engine_mtp(ids, h, n_tok, pos0, h_out, (int)want, pick, lg)) throw std::runtime_error("tierlm's engine can't run this step of the MTP block");
    return lg;
}

} // namespace tierlm
