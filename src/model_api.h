// src/model_api.h: the load options and reports the tools use (S1, rebuild/contracts/SPLIT_PLAN.md). Included by model.h.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tierlm {

// Load-time options. -1 / 0 mean "use the default".
struct LoadOptions {
    int max_ctx = 0;                 // 0 = the model's own context length (shared by all conversations, see parallel)
    // Conversations the model can hold and compute at once (eval_seqs). They share the max_ctx cache positions,
    // each taking what it needs; DeltaNet layers keep one small running memory per conversation.
    int parallel = 1;
    std::string device = "auto";     // "auto", "cpu", "gpu", or a ggml device name ("Vulkan0", "CUDA0")
    int flash_attn = -1;             // 1 on, 0 off, -1 default (on, unless TIERLM_NO_FA is set)
    int kv_f32 = -1;                 // 1 f32 cache, 0 f16, -1 default (f16, unless TIERLM_KV_F32 is set)
    std::string kv_type;             // "f16", "f32", "q8_0", "q5_0" or "q4_0"; overrides kv_f32 when set
    int batch = 0;                   // tokens per graph when reading a prompt; 0 = 256
    int experts_used = 0;            // override active experts per token (MoE); 0 = the model's value
    int vram_budget_mb = 0;          // most VRAM to use for weights + KV cache; 0 = whatever is free
    // VRAM kept free for the GPU's working memory (compute buffers, scratch, the driver); 0 = what vram_note says, else
    // 768 MB. After loading, tierlm measures what it really needs; if that's more, it loads again with that (once):
    // VRAM that runs out mid-reply isn't an error on Windows, the driver moves memory to system RAM and the GPU slows
    // down many times over.
    int vram_reserve_mb = 0;
    std::string vram_note;           // a file where that measured need is kept for the next load ("" = not kept)
    // How to split a model that doesn't fit in VRAM:
    //   "layers"   whole layers: the last ones (with their KV cache) in VRAM, the first ones in RAM.
    //              One GPU<->CPU hand-off per token; usually fastest, especially on Windows.
    //   "experts"  attention, router and KV cache of every layer in VRAM, then expert layers while they
    //              fit. Two hand-offs per RAM layer per token. Much faster for MoE models: on a laptop RTX 3070,
    //              Qwen3.6-35B-A3B went from 9.9 to 17 tok/s.
    //   "auto"     "experts" for mixture-of-experts models, "layers" for the rest (the default).
    std::string split_mode = "auto";
    bool repack = true;              // store CPU-side weights in ggml's faster repacked layout where it has one
    bool mtp = false;                // also load the MTP draft block, for speculative decoding (if the file has one)
    // With mtp: a DFlash 2 drafter beside the model (dflash_companion) is used instead of the MTP block (0.9.11).
    // TIERLM_DFLASH=folder: that one; TIERLM_DFLASH=0: never.
    bool dflash = false;
    // With device "auto" or "gpu": also use the other GPUs of the same kind (several NVIDIA cards with CUDA, say)
    // as further VRAM tiers, filled after the first one and before system RAM.
    bool multi_gpu = true;
    std::function<void(float)> progress;   // called while the weights are read, with the share done (0..1)
    // Hot experts: how often each expert has been picked, n_layer x n_expert (from earlier use of this model). With
    // experts in RAM, the most-used experts of each layer then go in VRAM ahead of whole expert layers, so most
    // picks are served from fast memory. Empty: whole expert layers, as before.
    std::vector<float> expert_usage;
    // Live hot experts: start from the busiest experts as above, then keep adjusting while the model runs: an
    // expert a conversation keeps picking moves into VRAM in place of one it stopped using (copied from
    // RAM between steps, a few per step). Needs expert_usage. The RAM part keeps a copy of every expert (more RAM:
    // the VRAM experts are in both), so any expert can come or go without reading the file again.
    bool live_hot = false;
    // (0.9.13) The MoE mailbox (see moe_worker.h): a token's expert layers in one GPU pass, the experts in RAM on a CPU
    // worker. On by default (one CUDA or ROCm GPU); false, or TIERLM_MAILBOX=0: the earlier way (the page's setting).
    bool mailbox = true;
    // (0.9.13) VRAM lent to experts (see Model::lend_): with the VRAM experts following the conversation on one NVIDIA
    // card, the VRAM a long prompt's steps need (their working memory) holds more experts while replies are written,
    // given back for the next long prompt. false, or TIERLM_LEND_VRAM=0: not done (the page's setting).
    bool lend_vram = true;
    // (engine) Replies' words by tierlm's own token engine (third_party/ggml/src/ggml-cuda/tlm-engine.cu) on models it
    // knows (Qwen4-35B-A3B first), all on one NVIDIA or AMD card: the step written for the model instead of ggml's
    // graph of general operations. TIERLM_ENGINE=0 or engine false: ggml's graph, as before.
    bool engine = true;
    // (engine) The new ggml-free engine (engine/families/<family>) for replies, in builds that have it for the model's
    // family (new_engine_families()): 1 on, 0 off (the engines above, as before: the page's "Engine: Legacy").
    // TIERLM_ENGINE (0, 1 or 2) wins over it.
    int engine_v2 = 0;
    // With engine_v2: the guesser (the MTP block or the DFlash 2 drafter) runs on the new engine too; false: on ggml's
    // graphs, as before. TIERLM_Q4X_MTP=0 / TIERLM_Q4X_DFLASH=0 win over it.
    bool engine_v2_drafter = true;
    // (engine) BF16 weights of the plain matrix products (attention, the shared expert, hyper-connections, the
    // output head) turned into Q8_0 as they are read: half the bytes a word reads and half their memory, at 8 bits'
    // accuracy (what Q8_0 GGUFs ship). NVIDIA's NVFP4 Qwen4 file keeps them all in BF16 (about 5 GB a word read).
    // TIERLM_BF16_Q8=0 or bf16_q8 false: kept as BF16.
    bool bf16_q8 = true;
    // Split context memory (0.9.8): -1 automatic (tierlm decides, see kv_split in model.cpp), 0 off (the page's setting:
    // the layout of 0.9.7, whole layers with their keys and values move to the CPU), 1 on wherever it applies and 2 off
    // (what Find the fastest settings measured faster for this model). TIERLM_KV_SPLIT=0/1 wins over it.
    int kv_split = -1;
    // The SSD tier: when the weights left for RAM don't fit in it, the least-used expert layers (then, for models
    // without experts, the first layers) are read from a drive as the model needs them instead of loaded (a memory
    // map, see MappedFile). ssd_dir: the folder on the drive to use; tierlm keeps a copy of those weights there
    // (<model>.tierlm-ssd, written once). Empty: they are read from the model's own file, where it is.
    std::string ssd_dir;
    // 1 always (as much as ram_budget_mb allows: the tests), 0 never (everything left goes in RAM, as before), -1 when
    // RAM is too small (the default).
    int ssd = -1;
    // Most RAM for weights; 0 = what's free less a margin for programs opened later (ram_keep_mb, or 3 GB or 12% of RAM if more).
    long long ram_budget_mb = 0;
    long long ram_keep_mb = 0;       // that margin, set by hand (0: the default)
};

// Where the time goes, accumulated over every eval_batch call (for profiling).
struct EvalStats {
    int calls = 0, tokens = 0;
    double build_ms = 0, alloc_ms = 0, input_ms = 0, compute_ms = 0, output_ms = 0;
    int splits = 0, copies = 0;                  // of the last graph: GPU<->CPU hand-offs and tensor copies
};

// Where the tier loader put things.
struct Placement {
    uint64_t gpu_weights = 0, cpu_weights = 0;   // bytes of weights in VRAM and in system RAM
    uint64_t pinned_weights = 0;                 // of cpu_weights, in pinned memory (see load)
    bool kv_on_gpu = false;                      // the whole KV cache is in VRAM
    int kv_gpu_layers = 0;                       // layers whose KV cache is in VRAM
    std::string mode;                            // split mode used
    int layers = 0;
    int attn_gpu = 0;                            // layers whose attention weights are in VRAM
    int ffn_gpu = 0;                             // layers whose feed-forward / experts are in VRAM
    int repacked = 0;                            // CPU-side weight tensors stored in the repacked layout
    struct Gpu { std::string name; uint64_t weights = 0, kv = 0; int layers = 0; };
    std::vector<Gpu> gpus;                       // per GPU (more than one with several cards): what it holds
    std::vector<bool> ffn_vram;                  // per layer: its feed-forward part (the experts, in MoE models) is in VRAM
    std::vector<std::vector<int>> hot;           // per layer: experts kept in VRAM by the hot-expert placement (all of
                                                 // them when ffn_vram is set; empty when none or not used)
    int hot_experts = 0;                         // experts in VRAM through the hot-expert placement, all layers
    uint64_t ssd_weights = 0;                    // bytes of weights read from the drive as needed (the SSD tier)
    int ssd_layers = 0;                          // layers with weights there (expert layers, in MoE models)
    bool ssd_ngram = false;                      // Flash-Next's n-gram table is there
    std::string ssd_file;                        // the file they're read from
    int cold_mapped_layers = 0;                  // split layers whose RAM experts are read from the model file as used
    // The weights held in RAM (plus 1 GB to work in) against the RAM that was free when loading. ram_need more than
    // ram_free: other programs hold RAM this model counts on, Windows will page, and replies run several times slower
    // (Flash-Next on a 64 GB PC: 18 tok/s that way, 74 after a restart).
    uint64_t ram_need = 0, ram_free = 0;
    bool ram_short() const { return ram_free > 0 && ram_need > ram_free; }
    uint64_t compute_gpu = 0;                    // the first GPU's working memory (compute buffers), bytes
    int vram_reserve_mb = 0;                     // VRAM kept free for it and the driver at this load
    // Every layer (attention, feed-forward/experts and its cache) in VRAM: only the token embedding table, which
    // is looked up by row and costs nothing per step, may be in RAM.
    bool all_on_gpu() const { return gpu_weights > 0 && layers > 0 && attn_gpu == layers && ffn_gpu == layers && kv_on_gpu; }
    // Work is shared between GPU and CPU (some layers or experts in RAM).
    bool split() const { return gpu_weights > 0 && cpu_weights > 0 && !all_on_gpu(); }
};

// The model families (GGUF general.architecture) this build's new ggml-free engine runs; empty: none (a build
// without it). Programs test TIERLM_ENGINE_SETTING to know LoadOptions::engine_v2 and Model::engine_running exist.
std::vector<std::string> new_engine_families();
#define TIERLM_ENGINE_SETTING 1

} // namespace tierlm
