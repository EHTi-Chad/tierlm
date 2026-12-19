# How tierlm works

## The idea

Large language models normally have to fit in GPU memory (VRAM) to run fast. **Mixture-of-experts (MoE)**
models change that. Each layer contains many small "expert" networks, and a **router** picks only a few of
them for each token. OLMoE-1B-7B, for example, has 64 experts per layer and uses 8.

Measured with `tierlm-inspect` on OLMoE (Q4_K_M, 3.92 GiB):

| Part | Share of the file | Used by every token? |
|---|---|---|
| Experts | 92.6% | No: 8 of 64 per layer |
| Attention | 3.8% | Yes |
| Output layer | 2.0% | Yes |
| Embedding table | 1.4% | One row per token |
| Router + norms | 0.2% | Yes |

So the small, always-used parts can live in fast memory, and the real question is where each of the 1,024
individual experts (64 per layer × 16 layers, about 3.6 MiB each) should go. If the busiest experts sit in
VRAM and the rest in RAM, or even on the SSD, a model far larger than the GPU can still run at usable speed.

| Tier | Example (RTX 5090 workstation) | Approx. read speed | Holds |
|---|---|---|---|
| VRAM | 32 GB GDDR7 | ~1,800 GB/s | Attention, router, norms, hottest experts, KV cache |
| RAM | 64 GB DDR5-6000 | ~90 GB/s | Warm experts, embedding table |
| SSD | NVMe | ~7 GB/s | Cold experts, read only when routed to |

## What is tierlm's own code, and what is borrowed

```
tierlm/
├── src/           tierlm's engine
│   ├── model_map     reads a GGUF header: every tensor's size, type, offset, layer, role
│   ├── planner       splits experts into units, assigns VRAM / RAM / SSD within a budget (dry run)
│   ├── tokenizer     byte-level BPE (GPT-2, Llama 3, Qwen splitting) and SentencePiece, added tokens
│   ├── encoder       embedding models (BERT, Nomic)
│   ├── vision        the vision encoder (Qwen3.5 / 3.6 mmproj files); image: decoding images
│   └── model         one compute graph for every supported architecture, KV cache, flash attention,
│                     batching, device placement
├── tools/         command-line tools and the web server
├── web/           the web page and dashboard (plain HTML/JS, no build step)
├── tests/         reference tests (Python, testing only)
└── third_party/
    ├── ggml/      math kernels, quantized formats, device backends, GGUF reader  (MIT, submodule)
    ├── httplib/   HTTP server                                                    (MIT, single header)
    ├── json/      JSON                                                           (MIT, single header)
    └── stb/       stb_image: decoding PNG / JPEG / GIF / BMP          (public domain or MIT, single header)
```

tierlm deliberately does **not** use llama.cpp. ggml supplies the tensor operations, the same way a game
engine relies on DirectX or Vulkan: fast matrix multiplies on quantized weights, rotary embeddings, flash
attention kernels, and backends for CPU, Vulkan and CUDA. Everything that decides *what* to compute and
*where* things live is tierlm's.

## How one token is produced

1. **Tokenizer.** Text is split into words, numbers, punctuation and whitespace (a hand-written version of
   the model's split pattern: GPT-2, Llama 3, Qwen2/3.5 or o200k, using generated Unicode tables), each piece's bytes are mapped to GPT-2's byte
   alphabet, and BPE merges join them into vocabulary tokens. Added tokens (such as OLMoE's dedicated
   whitespace-run tokens, or `<|user|>` in chat mode) are matched first, longest match wins.
2. **Embedding.** Each token ID becomes a 2,048-number vector.
3. **16 layers**, each:
   - **Attention.** RMSNorm, then Q/K/V projections. OLMoE normalises Q and K across the full width
     (QK-norm), then applies rotary position embeddings (GPT-NeoX style). The new keys and values are written
     into the **KV cache**, and **flash attention** compares the query with every cached key in one fused
     operation, with a causal mask so tokens never see the future.
   - **Router.** RMSNorm, then a small matrix scores all 64 experts; softmax turns scores into weights.
   - **Experts.** The top 8 run (`mul_mat_id` selects them per token): each is a SwiGLU feed-forward network.
     Their outputs are multiplied by their router weights and summed. OLMoE does not renormalise the top-8
     weights.
4. **Output.** A final RMSNorm and the output matrix give a score for each of the 50,304 vocabulary tokens.
   The server samples from these (temperature + top-p); `tierlm-run` takes the highest.

Then the chosen token is fed back in, and the loop repeats. Thanks to the KV cache, each new step processes
only that one token.

The steps above use OLMoE as the example. Other families are variations on the same design, described by a
handful of switches in `Hparams` (src/model.h), so one graph builder runs them all:

| Switch | Llama 2/3, Mistral | Mixtral | Qwen2 | Qwen3 | Qwen3 MoE | OLMoE |
|---|---|---|---|---|---|---|
| Feed-forward | dense | experts | dense | dense | experts | experts |
| RoPE layout | adjacent pairs | adjacent pairs | halves (NeoX) | halves | halves | halves |
| QK-norm | none | none | none | per head | per head | full width |
| Q/K/V biases | no | no | yes | no | no | no |
| Expert weights renormalised | | yes | | | yes | no |
| Tokenizer | Llama 3 BPE / SentencePiece | SentencePiece | Qwen BPE | Qwen BPE | Qwen BPE | GPT-2 BPE |

Grouped-query attention (fewer key/value heads than query heads), a head size independent of the model
width (Qwen3), tied input/output embeddings and Llama 3.1's RoPE frequency factors are handled for all of
them. The chat format (Tulu, ChatML, Llama 3, `[INST]`) is read from the model's own chat template.

**Hybrid models (Qwen3.5 / 3.6 / 3.8, GGUF archs `qwen35` and `qwen35moe`).** Three of every four layers replace attention with
**Gated DeltaNet**: a short causal convolution over the last four inputs, then a per-head running memory (a
128×128 matrix) that decays and is updated a little with every token (ggml's `gated_delta_net` op), followed by a
gated RMSNorm. Only every fourth layer uses full attention, with an output gate, per-head QK-norm and RoPE on the
first quarter of each head. Only those layers need a KV cache, so long conversations cost a quarter of the memory;
the running memories are small, fixed-size, and live with their layer on the GPU or in RAM. They can't be rewound,
so editing an earlier message recomputes the conversation. Draft (multi-token prediction) blocks in the file are
skipped and never loaded. The MoE versions (`qwen35moe`, e.g. Qwen3.6-35B-A3B) replace the feed-forward block
with routed experts (softmax, top 8, renormalised) plus a **shared expert** that runs on every token, scaled by its
own sigmoid gate; files that store each expert's gate and up weights as one tensor (`ffn_gate_up_exps`) are read
as-is, with one matrix multiply for both halves. **Qwen3-Next** (`qwen3next`, e.g. Qwen3-Coder-Next) is
the same math stored differently: its value heads stay grouped by key head (tierlm repeats each key head in
place instead of relying on ggml's tiled broadcast), beta and alpha come as one tensor interleaved per key head
(`ssm_ba`), and older files keep q, k, v and z interleaved per key head in one tensor (`ssm_in`).

## gpt-oss

OpenAI's gpt-oss models (and models built on them, such as HyperNova-60B) differ from the other families in a few
places, each checked against a NumPy reference written from Hugging Face's `modeling_gpt_oss.py`:

- **Attention sinks**: each head has one learned extra score that takes part in the softmax but points at nothing,
  so a head can attend "nowhere". ggml supports them in flash attention and in its softmax (`*_add_sinks`).
- **Sliding window**: every other layer (the even ones) sees only the last 128 tokens; those layers get their own
  mask. Their KV cache is still full length for now.
- **Biases** on Q, K, V and the output projection, on the router, and on every expert (`ggml_add_id` adds each
  pick's own expert's bias).
- **Routing**: the top 4 experts by score, then a softmax over just those four.
- **Experts**: a clamped SwiGLU, `(clamp(up, -7, 7) + 1) * g * sigmoid(1.702 g)` with `g = min(gate, 7)`
  (`ggml_swiglu_oai`), on MXFP4 weights.
- **YaRN, exactly**: gpt-oss stretches its 4,096-position training to 131,072 with YaRN. ggml's built-in YaRN rounds
  the band of dimensions that are blended to whole dimensions; gpt-oss is configured without that rounding
  (`"truncate": false`), and so is Hugging Face's reference. tierlm computes the blended frequencies itself, as
  Hugging Face does, and gives them to ggml's rope as per-dimension frequency factors (the mechanism Llama 3.1 uses),
  with the cos/sin scale `0.1 ln(factor) + 1`. The test model's band edges fall between whole dimensions, so the
  rounded version would fail it.
- **Tokenizer**: OpenAI's o200k split pattern, which also splits words where lower case turns to upper case
  (hand-written like the others; the tests compare it with the pattern itself on 3,000 strings).
- **Chat format ("harmony")**: a reply is several messages, the reasoning on the `analysis` channel and the answer on
  the `final` channel, or a tool call on `commentary` addressed `to=functions.NAME`. tierlm builds the prompt exactly
  as OpenAI's chat template does (tools as a TypeScript namespace; `tests/harmony_test.py` compares them byte for
  byte), stops only at `<|return|>` or `<|call|>`, and shows the reasoning as the usual collapsible "Thinking".

- **Experts in VRAM**: gpt-oss's experts have biases as well as weights. When a layer's experts are split between
  VRAM and RAM (the busiest in VRAM, or following the conversation), the weights are split and the biases are not:
  they are small (about 4 MB a layer for gpt-oss-120b), so the RAM part uses the file's and the VRAM part a whole
  copy, both looked up by the router's own picks. A pick that lives in the other part gets its bias on top of the
  zero expert's zeros and then a weight of 0, so the sum is the same as unsplit (the tests compare both with the
  reference at several splits). On an RTX 5090 with 64 GB of RAM at 32K context, gpt-oss-120b (MXFP4)
  writes 83-86 tok/s with the busiest experts in VRAM (2,043 of 4,608, doing 86-87% of the expert work) and 82
  following the conversation, against 45 with its experts in RAM. Loading it this way takes 79 s (74 s with its
  experts in RAM; up to 0.8.7 it took 3 minutes, its split layers put together in buffers made and zeroed afresh).

### Sliding-window layers: a ring instead of the whole context (0.9.3)

A sliding-window layer (Gemma 3 and 4, gpt-oss, Flint) only reads its last `n_swa` tokens, so since 0.9.3 it keeps a
ring per conversation instead of the whole context: `n_swa` + 4,096 (the most one step writes; the prompt batch is
capped to it) + 1,024 slack, so a step never overwrites what its own tokens still read, and a conversation can be cut
back by up to the slack without losing what the window needs (further back, it is read again from the start). Token
`p` of conversation `s` lives in cell `s*R + p % R`; the mask is worked out from positions (`p - n_swa < q <= p`)
rather than from cells. Saving, restoring and resizing a conversation copy the rings whole. Gemma 4 26B-A4B at 64K:
2.60 GB of context memory against 14.8 GB; gpt-oss-20b at 32K: 16 conversations fit in VRAM on a 32 GB card.
`TIERLM_SWA_RING=0` turns it off and `TIERLM_SWA_RING_EXTRA=N` sets the ring's extra length (tests use 48 tokens).

## Several conversations in the cache

A chat's whole conversation is sent with every request, and tierlm only reads the part that differs from what is
already in the KV cache. With one cache, any request for a different conversation throws the first one away: a
coding agent's side request (opencode titling a session, with its own short instructions) used to cost the next real
request a full re-read of the agent's 10,000+ tokens of instructions, about two minutes on a laptop.

So when a request would overwrite at least 256 tokens of the cached conversation, tierlm first copies that
conversation to system RAM (`Model::save`: the keys and values of its positions in every attention layer, which are
one contiguous block per layer, plus the DeltaNet layers' running memories and the MTP draft block's state). When a
later request continues a saved conversation further than the cache does, the saved one is copied back
(`Model::restore`) and only the new tokens are read. Up to 8 conversations are kept, within 4 GB and never more
than a quarter of the RAM that is free, least recently used dropped first. Hybrid models (Qwen3.5 / 3.6) can't
rewind their running memory, so for them a saved conversation is used only when the request continues all of it.

Measured on Qwen3-0.6B on 2 CPU threads: a 2,500-token agent prompt, a side request, then the next turn: 4.5 s
instead of about 45 s, the saved conversation copied back in 0.05 s, and the reply word for word the same as without
the side request. The tests save every model family half way through a conversation, read a different one, restore
the first and finish it, and compare with reading it straight through (identical, hybrid models included).

**Follow-up messages on hybrid models.** A hybrid model can't rewind, so it could only reuse the cache if the new
request repeated it token for token, and the last few tokens never did: the cache ends with the reply as the model
wrote it, after the prompt's own `<|im_start|>assistant` header (with Thinking off, an empty `<think></think>` block),
while the history came back as text without that block, and text can split into tokens differently from how the
model wrote it. So every follow-up read the whole conversation again (2,234 tokens, about 20 s, on an RTX 5090 with
Qwen3.8 Flash-Next). Three changes fix it:

- **A point to go back to.** The prompt is read in two parts: everything before the reply's own turn starts, then
  the turn's header. In between, `Model::checkpoint` copies the DeltaNet running memories (and the PLE and MTP
  states) at that point, and `Model::truncate` can go back to it instead of starting over.
- **History written as the model saw it.** With Thinking off, earlier replies are written back with the empty
  thinking block they were generated after.
- **The model's own tokens.** When the conversation's text continues all of the cache's text, the cache's tokens
  are kept (the same text) and only what follows is split into tokens.

Now a follow-up reads only the new message: 4,391 of 4,415 tokens reused on the RTX 5090, and on the laptop with
Qwen3.6-35B-A3B 176 of 208 tokens (the reply and everything before it). `TIERLM_TRACE_CACHE=1` prints where a
request stops matching the cache.

**Anchors: several points to go back to** (since 0.8.7). A coding agent doesn't only add to a conversation: it
rewrites earlier turns, most often replacing old tool results with a short note to save context. With one point to
go back to (the last turn's start), any such change sent a hybrid model back to the beginning. Now the model keeps
up to 12 checkpoints (`TIERLM_ANCHORS`; at most 1.5 GB of RAM, `TIERLM_ANCHORS_MB`): while a prompt is read, one is
taken at each turn's start that is at least 1,024 tokens after the one before (`TIERLM_ANCHOR_EVERY`), besides the
end of the system message and the last turn's start. A checkpoint is only the running memories (the keys and
values before it are still in the cache), and `Model::truncate` goes back to the last one before the change. When
there are too many, the one whose neighbours are closest goes, so those kept stay spread over the conversation.
The draft block's state is kept per checkpoint too.

Flash-Next IQ3_XXS on the RTX 5090: a 5,237-token agent conversation (a 2,474-token system message, a file, two
tool results) sent again with the tool results replaced by one line, 3,529 tokens. Before: all 3,529 read again
(10.5 s). With the system message loaded from the drive but no anchors: 1,055 read (about 3 s). With an anchor at
the turn before the change (anchors every 512 tokens in this test): 75 read, 0.5 s. The reply was the same text
as after reading the changed conversation from the start (temperature 0, fixed VRAM experts).
The idea of keeping several conversations' prompt caches comes from other engines: llama.cpp's server keeps several
slots, and Magnitude shares cached prompts between concurrent agent sessions.

### Openings saved on the drive

A coding agent starts every session with the same instructions and tool descriptions, often 10 to 20 thousand
tokens, and a hybrid model (Qwen3.5, Qwen3-Next, Flash-Next) can't go back to the end of them once a conversation
has moved on: its running memory can't be rewound, so the next session reads them all again.

Since 0.8.7 the first time a system message of 1,024 tokens or more is read, tierlm stops at its end and writes
what the model holds there to `tierlm-cache/` next to the settings file: the context memory of those tokens, the
hybrid layers' running memories, the draft block's state (`tools/prompt_cache.h`). The writing happens on another
thread while the request goes on. A later conversation that starts with the same tokens loads that file instead of
reading the text, also after tierlm or the model has been started again, and a hybrid model gets its point to go
back to for free.

- **What must match.** The file is named by a fingerprint of the model's line (file name, size and date, the
  architecture, context memory precision, experts per token, whether a draft block is loaded) and the tokens, and
  holds both; they are compared exactly before anything is used. A file that turns out not to fit is deleted and
  the text is read as before.
- **Size.** Up to 8 GB in all (`prompt_cache_gb` in `tierlm-settings.json`, 0 turns it off); the oldest-used files
  go first. Nothing is written when the drive would be left with under 10 GB, or RAM is short for the copy.
- **Not** with several connections or images in the opening, for now.

Flash-Next IQ3_XXS on the RTX 5090, 64K context, 16-bit context memory, a 2,474-token system message: read at
324-350 tok/s (7.1-7.6 s) the first time and saved as a 199 MB file; every later conversation with it, in the same
run or after a restart, loaded it in 0.13-0.22 s. The replies were the same text as without the cache (temperature
0, 4 guesses). At that rate a 20,000-token opening is about 1.6 GB on the drive.

## Embedding models (a second model)

Search and document-comparison tools need an embedding model next to the chat model. These are encoders (BERT-style:
`bert`, `nomic-bert`), small enough to live whole on one device, so they get their own small engine
(`src/encoder.cpp`) instead of the tier loader:

- **The graph**: token embeddings (plus learned position embeddings for BERT; Nomic rotates Q and K instead, NeoX
  layout), a LayerNorm, then per layer attention in **both directions** (no causal mask, no KV cache: the whole text
  is read in one pass), a residual and LayerNorm, the feed-forward block (BERT: exact erf GELU with biases; Nomic:
  SwiGLU without biases), a residual and LayerNorm. The last layer's states are pooled as the file says: averaged
  (`mean`), or the first token's (`cls`).
- **The tokenizer**: WordPiece, written for tierlm like the others. Text is cleaned (control characters dropped,
  spaces normalised, CJK ideographs spaced out), uncased models fold each character to lower case without accents
  (Unicode NFD minus combining marks; tables generated from the Unicode database, Hangul computed), punctuation is
  split off, and each word is cut into the longest vocabulary pieces from the left.
- **Placement**: on the GPU when the model fits with plenty to spare after the chat model, else on the CPU.
- **Sharing the GPU**: the chat model and the embedding model take one lock per step (`device_mutex`), so an
  embedding request waits for at most one token of a chat reply, not the whole reply. Measured on the CPU with a
  13-second reply streaming: each embedding request answered in about 0.06 s.

Checked like everything else: `tests/tiny_encoders.py` compares tiny random `bert` (CLS and mean pooling) and
`nomic-bert` models with a NumPy forward pass (worst difference 4e-7), and the WordPiece tokenizer with Hugging Face's
own BERT tokenizer, uncased and cased, on strings with accents, CJK, Korean, Turkish, control characters and words too
long for the vocabulary (all identical).

## Images (the vision encoder)

Qwen3.5 / 3.6 read images with a vision encoder stored in a separate `mmproj-*.gguf` next to the model. tierlm loads
it with the model (`src/vision.cpp`: on the GPU when there's room after the model; else its weights stay in RAM and
a GPU with a little room still does the heavy work, ggml copying the weights over op by op ("op offload", worth it
because an image is thousands of patches); else the CPU) and follows Qwen's
own code (Hugging Face transformers' `Qwen3_5VisionModel` and `Qwen2VLImageProcessor`):

- **Resize**: the image keeps its shape; both sides become multiples of 32 and the pixel count stays within the
  limit (2,048 "image words" by default: one per 32 x 32 pixels), with an antialiased bicubic filter. Values are
  scaled to -1 .. 1.
- **Patches**: 16 x 16 squares, listed 2 x 2 block by block (the order the merge step needs). The patch layer is a
  3D convolution over two copies of the image (Qwen treats an image as a 2-frame video); with both frames the same
  that is one linear layer with the two halves of the kernel added, done once at load.
- **Positions**: a learned 48 x 48 table, bilinearly resampled to the image's grid (corners aligned), is added; in
  the blocks, 2D rotary positions (row and column, a quarter of each head each, ggml's vision rope).
- **Blocks**: LayerNorm, attention over the whole image (flash attention with 16-bit keys and values for big
  images, more than 1,024 patches, so a scanned page doesn't need N x N scores per head), GELU (tanh form, written
  out: ggml's own reads a 16-bit table on the CPU) MLP.
- **Merge**: LayerNorm, each 2 x 2 block becomes one vector, and an MLP maps it to the chat model's width.

**In the chat model** (`Model::add_image`): an image's words are registered once (keyed by a fingerprint of the
file, so the same image sent again with each turn isn't read again) and fed like tokens, as ids above 2^30 that
the step swaps for the words. Qwen gives positions in 3 parts (image, row, column), interleaved over the rotated
dimensions (`rope.dimension_sections`, ggml's IMROPE): text has all three equal, which is plain RoPE, so text-only
steps are unchanged; an image's words get (start, start + row, start + column), and text after it continues at start
+ max(rows, columns), as Qwen's `get_rope_index` does. The attention mask still follows the order of the tokens.
Each conversation keeps its tokens' positions, so cached and saved conversations, rewinding and several
conversations at once work with images too; an image cut across prompt chunks finds its start in the earlier part.

Checked by `tests/tiny_vision.py` against Hugging Face's own Qwen3_5ForConditionalGeneration (PyTorch) on a tiny
random model: patches identical; image words within 7e-7 (3e-5 with flash attention on a 1,152-patch image); a
model reading images between text within 1e-4 of Hugging Face's logits (the text-only difference of the two
implementations), whether the prompt is fed at once, a token at a time or in pieces that cut an image in two; the
resize within about 1 of 255 levels of PIL's.

## Flint

Recursive's Flint (40B-A2.5B, a coding model) mixes pieces tierlm already had: attention sinks and sliding-window
layers (as gpt-oss, a 513-token window), per-head QK-norm (as Qwen3), and a shared expert (as Qwen3.5 MoE, but added
in full, without a gate). What's new: each expert is scored by its own **sigmoid** (not a softmax over all of them),
the top 6 of 256 are picked and their scores renormalised; the **first layers are dense** (an ordinary feed-forward
block, no experts); and only the sliding-window layers **rotate positions**: the full-attention layers use none.
Checked against a NumPy version of Hugging Face's `modeling_flint.py` (a dense layer, a sliding MoE layer and a full
MoE layer; 2e-6), also split between a stand-in GPU and RAM. Its tokenizer's word splitting and its chat format
(GLM-style, `<|user|>`) still need the real model files to check against.

## Nemotron 3.5 (Mamba-2 and LatentMoE)

NVIDIA's Nemotron 3.5 (`nemotron_h_moe`; Bolt 74B-A9B has 88 blocks) is built differently from the other families:
a block is **one** thing behind one norm, added back to the stream, not attention followed by a feed-forward part.

- **Mamba-2** (40 of Bolt's 88 blocks) is the model's running memory, in place of most of the attention. One
  projection gives, per token, an output gate z, a step size dt per head, and x with B and C, which first pass a
  short causal convolution. Each head keeps a state of [head width x 128] numbers:
  `state = state * exp(dt * A) + dt * (x outer B)`, `y = state . C + D * x`, with `dt = softplus(dt + bias)` and
  A negative, per head. Then `y * silu(z)`, normed group by group, and back to the model's width. The state is a
  fixed size per conversation whatever its length (about 4 MB a block for Bolt), so like Qwen3.5's DeltaNet layers
  it can't be rewound: tierlm keeps the same snapshots, anchors and undo points for it (the scan keeps the state as
  it was 1, 2, ... tokens back when a check of guesses may be partly undone).
- **Attention** (8 blocks) is plain causal attention with **no position encoding**: the Mamba blocks carry the order.
- **LatentMoE** (40 blocks): the router reads the full width and scores each expert with its own sigmoid; the
  experts are chosen with a per-expert bias added and weighted without it, the weights renormalised and scaled
  (x5). The experts themselves work in a narrower **latent** width (1024 of 4096) between a down and an up
  projection, with no gate: up, relu squared, down. One shared expert at full width is added. Blocks have
  **different numbers of experts** (240 to 496 in Bolt), of different widths, and their own count per token.
- NVIDIA's 4-bit files store the Mamba projections as NVFP4 with one more number each, a scale on the result.

Checked against a NumPy version of the model math (`tests/tiny_nemotron.py`: all three kinds of block, uneven
expert counts and widths; 3e-6 for a whole prompt, one token at a time, saved and restored, three conversations at
once, and guesses partly undone), also split between a stand-in GPU and RAM, and the NumPy version itself against
llama.cpp. The tokenizer's word splitting (Mistral's Tekken) is checked against Hugging Face's `tokenizers`.

Not yet: experts in VRAM by use (the blocks' uneven expert counts need the split to work per block; whole expert
layers go to VRAM or RAM instead), images, and the real files on smaller cards.

First run on the real file (Bolt 74B-A9B, 22 GB file, RTX 5090, the whole model in VRAM, 16K context): replies
at 137-147 tok/s, a 3,286-token prompt read at 2,400-2,900 tok/s; answers right with thinking on and off, and a
correct tool call.

**The Mamba state on the GPU.** ggml's Mamba scan runs on CUDA, and on CUDA it also keeps the state as it was 1, 2,
... tokens back, the undo points of a check of guesses. Vulkan's scan doesn't keep them, so on a GPU other than
CUDA a check of guesses has the recurrence written out with operations every backend has (softplus, exp, multiply,
add, sum), token by token, keeping the states between the tokens. Both give the same numbers (the test runs both);
on CUDA the scan is faster (139 against 114 tok/s on an RTX 5090). `TIERLM_MAMBA_UNROLL=N` writes it out for
batches of up to N tokens anywhere, `TIERLM_MAMBA_UNROLL=0` never.

## DeepSeek V4

DeepSeek V4 Flash (`deepseek4`; 43 layers, 256 experts with 6 used per token) is checked against a NumPy version of
Hugging Face's own code (`tests/tiny_deepseek4.py`, which is checked against the `transformers` model itself by
`tests/tiny_deepseek4_hf.py`).

- **Hyper-connections**: the model carries 4 streams of its width instead of one. Before each attention and expert
  block, a small projection of the streams gives, per token, how much of each stream goes in, how much of the block's
  output goes back to each, and a 4x4 mixing of the streams, made doubly stochastic by 20 rounds of Sinkhorn. That
  last part is a few dozen numbers a token: since 0.9.1 ggml's fused hyper-connection ops (`ggml_dsv4_hc_comb`,
  `_pre`, `_post`) do it on the GPU, where 0.9.0 worked it out on the CPU (`d4_hc_weights`, still used for other
  stream counts), which made the GPU wait twice in every layer. A last mixing turns the streams into one before the
  output.
- **Attention**: one shared key-value head 512 wide (the values are the keys), attention sinks, rotary position on
  the last 64 dimensions only and rotated back on the output, and a grouped output projection. Each layer is one of
  three kinds: a **sliding window** of 128 tokens alone; **CSA**, which also compresses every 4 tokens into one entry
  (overlapping windows, softmax-weighted) and lets each token read the 512 entries an **indexer** scores highest
  (its own small queries and keys, ReLU, weighted per head); or **HCA**, which compresses every 128 tokens into one
  entry and reads them all. The compressed layers use another rotary base, with YaRN.
- **Memory** per conversation: rings for the window and for the rows not yet compressed (kept 64 positions longer
  than needed, so a check of guesses can be undone by position), and the compressed entries, about 6.6 KB per token
  of context in all. Going back further than 64 positions starts the conversation again. The rows CSA picks are read
  straight from the cache; the indexer scores long prompts in chunks of tokens, so its scores never all exist at once.
- **Experts**: sqrt(softplus) scores, the first 3 layers routed by a table from the token id (hash routing, so they
  are never split by use), weights renormalised and scaled by 1.5, and SwiGLU with clamped inputs (10) in the routed
  and the shared expert.
- Its tokenizer is DeepSeek V3's; its chat format is V3.1's, with a thinking switch. Tool calls in its own format
  (DSML) aren't read yet.

## Gemma 3 and Gemma 4 (0.9.1)

Text only for now. Both are checked against Hugging Face's own code on tiny random models (`tests/tiny_gemma3.py`,
`tests/tiny_gemma4.py`): whole prompts, one token at a time, saved and restored, three conversations at once.

- **Shared by both**: the embedding scaled by sqrt(width); norms after attention and after the MLP as well as
  before; GELU (tanh) instead of SiLU; q/k norms per head; sliding-window layers (5 of every 6) with their own RoPE
  base (10,000), full-attention layers with the model's; an optional final logit softcap (30 in Gemma 4). Gemma 3's
  files store norms as 1 + w (the converter adds it); Gemma 4's are used as they are.
- **Gemma 4's attention**: the full-attention layers have wider heads (512 against 256 in the big models) and fewer
  key/value heads, and in the 31B and 26B reuse the keys as values (no value projection). They rotate only the first
  quarter of each head (proportional RoPE: the file's `rope_freqs` leaves the rest still). Values are normed without
  a weight; the attention scale is 1 (the q/k norms set it). Each layer's cache has its own width.
- **Shared caches** (E2B, E4B): the last layers keep no cache of their own and read that of the last earlier layer of
  their kind; their MLPs are twice as wide. Those layers' memory isn't counted or allocated.
- **Per-layer inputs** (E2B, E4B): a second token table (one small row per layer) plus a projection of the
  embedding gives each layer an extra input, which a gate, GELU and a projection add to the stream after the MLP.
- **The 26B A4B's MoE block**: a dense MLP and 128 experts (8 used) side by side, each with its own norms, added. The
  router reads the residual stream normed without a weight, times its own scale and 1/sqrt(width); weights are a
  softmax over all experts, the top ones renormalised, times a scale per expert.
- **Layer output scale**: each layer's output is multiplied by a learned number.
- **Chat**: Gemma 3's `<start_of_turn>` format (the system message goes at the start of the first user turn), and
  Gemma 4's `<|turn>` format with a system turn. Gemma 4's thinking switch is `<|think|>` in the system turn; with it
  off, the reply starts after an empty thought channel when the file's own template does that (the 26B and 31B;
  the E2B and E4B weren't trained with one and start thinking aloud after it). Its thought channel
  is shown as tierlm's `<think>` block, and earlier replies go back without their thinking.

## Speculative decoding

When a model doesn't fit in VRAM, generating a token is limited by how fast its weights in RAM can be read: a dense
27B model with 14 GB in RAM manages about 3 tokens/second on a laptop. Speculative decoding gets several tokens
out of each read. Qwen3.5 / 3.6 / 3.8 and Qwen3-Next ship a small **MTP draft layer** (multi-token prediction):
one full-attention block that takes the token just chosen and the model's last hidden state, and predicts the
next token. Unsloth publishes it as a separate `mtp-<model>.gguf`; tierlm loads it from either place.
Qwen3.8 Flash-Next's draft block works on its hyper-connection copies: it reads the model's copies before the last
stream mixer (`hidden_width()` = copies x width), puts each one beside the token's embedding through `eh_proj`, runs
one full-attention MoE block with its stream mixers, and mixes the copies back with its own last mixer
(`nextn.hc_head_*`). Unsloth's "shared" file leaves out the token table and uses the model's.

Each step (`src/speculate.cpp`):

1. **Guess.** The draft layer runs up to `draft_max` times (default 3 for dense models, 2 for MoE: each guess an MoE model checks brings in its own experts), feeding its own hidden state forward,
   which is cheap: one layer, usually in VRAM.
2. **Check.** The model evaluates the chosen token and the guesses in **one pass** (`Model::eval_ex`), producing a
   prediction for every position. Its weights are read once for all of them.
3. **Keep.** At each position the model's own token is picked from its prediction, with the normal sampling
   settings; while it equals the guess, the next position is checked too. At the first difference the model's
   token is kept and the rest are undone (`Model::accept`): attention layers just forget the extra keys and
   values; DeltaNet layers, whose running memory can't be rewound, restore it from a per-token snapshot that
   ggml's `gated_delta_net` op keeps for exactly this, along with the convolution's last inputs. Flash-Next's
   per-layer embedding keeps a short convolution of its own, rewound the same way (since 0.8.5; until then
   Flash-Next didn't guess at all).
4. **Catch up.** The draft layer re-reads the kept tokens with the model's real hidden states, so its own cache
   matches what the model saw.

Every token that comes out is the model's own choice at that position, so with temperature 0 the reply is the
same as without speculation (the tests check this, also with scripted, partly wrong guesses that exercise every
undo depth). The draft layer's math is checked against a NumPy version of Hugging Face's MTP block (Flash-Next's,
against one built from Hugging Face's own layers).

**Sampling** (temperature > 0, since 0.8.5). Checking the model's own draw against the draft layer's single best
guess keeps few guesses when the model is really choosing between words: a story at temperature 0.7 kept under half.
So with sampling, tierlm uses **speculative sampling**: each guess is drawn from the draft layer's own probabilities
q (after the same penalties, temperature and top-k/top-p/min-p as the reply), and kept with probability
min(1, p/q), where p is the model's. At the first one not kept, the token is drawn from what p has left over q
(p - q where positive, renormalised); when every guess is kept, one more token from p. The reply's odds are exactly
the model's own: `tests/tiny_flashnext_mtp.py` draws 8,000 three-token replies with and without it on a
16-token vocabulary (40% of guesses kept) and compares them with a chi-square test, token by token, in pairs and
whole. Flash-Next IQ3_XXS on an RTX 5090, 4 guesses: a story at 0.7 went from 46-52 to 63 tok/s (55 without
guessing); prompts at 0.7 from 67-73 to 77-90.

**Kept plans** (since 0.8.7). A round of guessing runs three kinds of graph in turn: the draft block for one
token (once per guess), the model's check, and the draft block catching up. ggml's scheduler holds one placed graph
at a time, so each of them was built and placed again every round, and the reply's one-token graph that tierlm
keeps to run again (about 3 ms a token saved) never survived a round. Measured on Flash-Next with `TIERLM_PROFILE`:
1.0 ms to build and 2.7 ms to place the check's graph, of a 45 ms check, and the same kind of work again for each
of the draft block's steps. Now the check and the draft block's one-token step each have a scheduler of their own,
with its own working memory, where their graph stays placed and is run again with new inputs (positions, cache
cells and masks are inputs already), until the cache span or the number of guesses changes. Undoing guesses reads
the snapshots straight from the check's own memory, which nothing else writes over.

The cost is VRAM: a check keeps a copy of every DeltaNet layer's memory per guess, so its working memory is large
(571 MB for Flash-Next with 4 guesses, where the largest prompt batch needs 548 MB). It is counted with the VRAM
kept free at load, so that many fewer experts fit: 10,729 instead of 11,005 of Flash-Next's 24,576 on an RTX 5090,
still 90% of the expert work. The plans are made only for models with a draft block, and only when the check's
memory is under 1/32 of the card (`TIERLM_PLANS=1`: always, `=0`: never).

Since 0.9.4 the check has no scheduler of its own: its graph stays placed on the model's scheduler, whose working
memory is there for prompt steps anyway and is larger than a check's (Flash-Next on an RTX 5090: 2.5 GB for a
4,096-token step; a check of 9 tokens needs 1.5 GB at a 256K context). So nothing extra is kept free on the card
(at 64K: 9,470 experts in VRAM instead of 8,930), and at long contexts, where a second working memory was too big
to make, the check is no longer built and placed every round. The reservation covers the widest check that fits
(`Model::check_width`). The draft block's two kinds of step keep their own small schedulers: one token for each
guess, and the catching-up after a check, which beside a quantized cache goes two tokens at a time (the GPU's
attention reads such a cache as it is for one or two tokens; for more it first makes f16 copies of all its keys and
values: 518 MB of working memory for a 9-token step at 256K). A prompt step, the reply's one-token graph or a check
of another size takes the scheduler from the check, which is then built and placed again (about 3 ms for
Flash-Next's 9,126 nodes; each size's graph is built in memory of its own, so its tensors come back where they were
and the GPU's recording of it still fits).

How many guesses per check: the set number, or up to 8 when the draft block is sure of them (since 0.9.5;
`Speculator::set_adaptive`, `TIERLM_DRAFT_ADAPT=N`). Checks come in two sizes, the set number and the many, so their
graphs are seldom laid out anew. A check goes to the many when the guesses past the set number are expected, together,
to bring in more than their places in the check cost: their chances (the draft block's sureness, times how much of it
the block has lately earned) against the reply's speed times the measured cost of a token more in a check. Built in
0.9.4, it gained nothing then (Flash-Next at 256K: 77.6 tok/s with 3 guesses, 76.0 with 3 or 8), as a token more in a
check cost about what a token costs anyway. With 0.9.4's faster Flash-Next that changed: on an RTX 5090 over 12
500-token code replies, 105.6 tok/s with 3 guesses, 109.4 with 5, 114.9 with 7, and 116.2 with 3 or up to 8 (120 to
130 once settled, 7 tokens a check). At first each guess past the set number had to pay on its own, and one load stayed
with 3 guesses all along (99.5 tok/s); judged together they go to 8 on every load. Where a token more costs a lot
(an 8 GB laptop with experts or layers in RAM: Qwen3.6-35B-A3B, Qwen3.6-27B) it stays at 4 to 5 tokens a check and
the speed is unchanged; so is Qwen3.8-27B's on the RTX 5090.

The draft block's experts also go into VRAM before the model's own (since 0.8.7; `TIERLM_MTP_VRAM=0` for the old
placement by use): the draft block runs once per guess, so its experts in RAM cost a GPU-to-CPU round trip each time.

RTX 5090 (32 GB), Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11, Flash-Next UD-IQ3_XXS with its MTP file, 64K
context, 12 threads, VRAM experts following the conversation, 4 guesses, 500-token replies, one session:

| | Four answers, temperature 0 | A story at 0.7 | Guessing, per check | Checking, per check |
|---|---|---|---|---|
| 0.8.6 placement of the draft block's experts | 65.0 tok/s average | | 7.4 ms | |
| Draft block's experts in VRAM first | 71.7 | | 3.9 ms | |
| (later session) without kept plans | 77.3 (69.3-87.4, 16 replies) | 57.5 (54.5-61.3) | 3.5-4.5 ms | 33.5-41.6 ms |
| With kept plans | **86.5** (76.1-96.6, 24 replies) | **66.5** (62.9-69.9) | 2.7-2.9 ms | 29.3-39.1 ms |

The two pairs of rows are from different sessions (a session's speeds depend on how much of the n-gram table Windows
has cached), so compare within a pair. Replies are identical with and without kept plans (`tests/tiny_flashnext_mtp.py`,
`tests/tiny_qwen35.py`).

Also measured and not kept: choosing the number of guesses per check from how sure the draft block is (stop when
the chance that a guess is kept, calibrated per place as the reply goes, falls under what one more checked position
costs). With at most 4 guesses it matched a fixed 4 on answers (76.9 against 77.3 tok/s) and was slower on a story
(54.5 against 57.2); allowed up to 8 it was slower everywhere (65.3 on answers), because the model's check gets
slower per position past 4. A fixed count stays.

**Measured.** RTX 3070 laptop, Qwen3.6-27B MTP Q4_K_M with 23 of 64 layers in VRAM, 16K context, 8-bit KV:
3.0 tok/s without speculation; 3.9, **5.3** and 4.1 tok/s with 2, 3 and 4 guesses per check. At 3 guesses a check
produced 2.6 tokens on average and 53% of guesses were kept. More guesses stop paying once the later ones are rarely
kept but still cost a position in the check, so 3 is the default.

**Prompt lookup.** A second source of guesses, for every model, with or without a draft layer: when the last 3 to
6 tokens also appear earlier in the conversation, the tokens that followed them there are the guess
(`Speculator::lookup_guesses`, searched from the most recent place back). Replies often repeat what's already in the
conversation: a file being rewritten with a small change, code being quoted, names and paths. Those guesses go
through the same check and undo as the draft layer's, so the reply is the same. Lookup guesses are used when there is
a match, the draft layer's otherwise. The guess length adapts: after a guess the model rejected at once, the next
lookup guess is a single token (cheap to check); after a fully kept one, twice as long, up to the maximum, which
depends on where the model lives: 8 with everything in VRAM, 6 for hybrid models (each guessed token needs an undo
copy of the DeltaNet memory, about 60 MB for Qwen3.6-35B-A3B), 4 for MoE models with experts in RAM (each guessed
token picks its own experts, which the CPU has to read). The tests check long guesses (8 at a time, wrong at
different depths) on every hybrid variant.

Lookup also checks that it pays for itself. A checked guess is not free: on a MoE model each guessed token reads its
own experts, so a wide check can take much longer than one token, and a miss gets nothing for it. Reasoning text
matches earlier text often (the question's numbers, the model's own markers) but continues differently, so on a fast
GPU those misses added up: gpt-oss-20b on an RTX 5090 wrote a short worked answer at 135 tok/s with lookup and 234
without. So the speculator times every step: plain steps (no guess) keep a running average, and lookup checks are
added up in rounds of four. When a round gave fewer tokens per second than plain steps would have, lookup pauses (16
steps, then twice as long each time it loses again, back to 16 when it wins) and tries again later, in case the reply
starts repeating text. After the change: 270 tok/s on the same question, while rewrites keep their gain (Qwen3-0.6B
on 2 CPU threads, a rename in 1.6 KB of code: 12.5 → 18.6 tok/s; a short maths answer: 15.5 → 15.0, within noise).
The timing decides only whether to guess, never what the reply says.

**Measured** (Qwen3-0.6B Q8_0 on 8 CPU threads, temperature 0, same reply with and without): rewriting 2.6 KB of
code with one word renamed, 10.5 → **27.7 tok/s** (6.6 tokens per check, 203 of 212 guesses kept); writing new
code, 12.1 → 12.1 tok/s (lookup found few matches and the adaptive length kept misses cheap).

**Flash-Next on the RTX 5090** (UD-IQ3_XXS, 25.7 GB of experts in RAM, busiest experts in VRAM, Ryzen 9 9950X3D,
64 GB DDR5-6000, 12 threads, Unsloth's `mtp-...-shared-Q8_0.gguf`, 4 guesses, four 500-token answers at
temperature 0): 61.6 tok/s without guessing, **84.3** with it, 3.1-3.6 tokens per check. A check of 4 guessed words
costs about 35 ms against 18 ms for one word: each distinct expert the words pick is read once, and most of them are
already in VRAM. With the experts in RAM instead, checks cost too much and guessing lost (47 against 48 tok/s), which
is why Find the fastest settings measures the VRAM-expert splits with guesses too.

**Guessing from the VRAM experts (self-draft, 0.9.0).** A mixture-of-experts model with no draft block can still
guess ahead when its experts are split between VRAM and RAM: the RAM experts are what makes a step slow, so a step
that uses only the VRAM experts is a cheap, rough copy of the model. While guessing, `Model::set_hot_only` adds a bias
to the router's scores (0 for an expert in VRAM, -1e9 otherwise), so each layer picks its best experts among those
in VRAM; the picks are mapped to the VRAM copies with the same maps live hot experts keep up to date, so the whole
guessing step runs on the GPU (a first version did that bookkeeping on the CPU and was slower than not guessing).
The guesses are then checked with all the experts in one pass, as with a draft block, so the reply is exactly the
model's own. Before guessing, `draft_mark` copies the running memories of hybrid models (DeltaNet states) and
`draft_rewind` puts them back after. Not for Qwen3.8 Flash-Next (its sparse attention), Mamba or PLE models, or when
some layer has fewer experts in VRAM than it uses per token. Measured on an RTX 5090 (Ryzen 9 9950X3D, 64 GB
DDR5-6000, 12 threads): gpt-oss-120b MXFP4, busiest experts in VRAM, 32K: 84.7 tok/s without guessing, 94.5 with 3
guesses, 100.4 with 6, 77.7 with 8; Qwen3.6-35B-A3B Q4_K_M with `--vram-limit 8000`, its VRAM experts learned on that kind of reply (77% of the expert
work): 72.4, 87.3 with 4, 100.1 with 6; with experts learned from other chats (36% of the reply's work), 63 with 4.
With most experts in RAM the guesses miss more and cost more: DeepSeek V4 Flash (about 96 GB on 32 GB of VRAM) was
slower with every guess count.

**KV cache precision.** The cache can be stored at 8 bits (`q8_0`, about 1% from exact) or 4 bits (`q4_0`), which
leaves VRAM for more of the model's layers. Quantized caches are read by flash attention, which turns on with them.

## Using the CPU fully

**One CPU engine per generation.** Release builds ship ggml's engines as separate files: a CPU engine for each x86
generation (plain x86-64, SSE4.2, AVX, AVX2, AVX-VNNI, AVX-512, Zen 4, AMX) plus CUDA and Vulkan. When tierlm starts
(`src/backends.cpp`), ggml scores each CPU engine against the processor and loads the best one; a GPU engine whose
driver isn't installed simply doesn't load. So a 2010 PC runs the plain build and a Ryzen 9000 runs the Zen 4 build
with AVX-512, from the same download. The hardware card shows which instruction set is in use.

**Repacked weights.** Weights the CPU computes with are stored in ggml's repacked layout where one exists (Q4_0,
Q4_K, IQ4_NL, and Q2_K with AVX-512, on x86): several rows interleaved so its matrix kernels read whole blocks at
once. Results are the same (checked to 3e-6); reading a prompt on the CPU was 3.5x faster in testing. Generation is
limited by RAM speed either way. The embedding table, looked up by row rather than multiplied, keeps the plain layout.

## Memory and devices

- **Weights** are read from the GGUF file into a buffer on the chosen device (`ggml_backend_alloc_ctx_tensors`
  plus `ggml_backend_tensor_set`), streamed tensor by tensor.
- **KV cache**: one K and one V tensor per layer, `[head_dim, n_kv_heads, max_ctx]`, stored in **f16** (half
  the size and traffic of f32), or 8 or 4 bits. New entries are written by index (`ggml_set_rows` with the token
  positions as input), and attention reads the cache in steps of 256 positions, the ones not written yet masked
  out, so the graph keeps the same shapes from one token to the next (see CUDA graphs below). Truncating a
  conversation just moves `n_past` back.
- **Scheduler.** Graphs run through `ggml_backend_sched`, with the main device first and the CPU as fallback,
  so any operation a GPU backend can't run is sent to the CPU automatically. Compute memory is reserved once,
  for the largest graph (a full 256-token batch at the end of the context), so it is not re-planned on every
  token. Long prompts are processed in batches of 256 tokens.
- **Routing capture.** When asked, each layer's expert ranking (`argsort` of router probabilities) is marked
  as an output and read back after the step. This is what feeds the dashboard's expert map, and it will feed
  the hot-expert cache.
- **VRAM kept free.** On Windows a GPU that runs out of memory quietly borrows system RAM through the driver, and
  the work on it gets about 20 times slower (Qwen3.8 Flash-Next fell to 1.2-1.7 tok/s on an RTX 5090). So the
  loader keeps VRAM free for the GPU's working memory: after loading, it reads how big the scheduler's compute
  buffers really are, adds scratch for the GPU engine and the driver (1/32 of the card, 192 to 640 MB:
  `TIERLM_VRAM_SCRATCH_MB`), and if that is more than it kept, loads once more with that much kept, remembering it
  per model, context, batch and split kind next to the learned expert use (`<usage>.vram`). Up to 0.8.3 the scratch
  was 640 MB on every card; on an RTX 3070 Laptop (8 GB) with Qwen3.6-35B-A3B, 400 MB kept in all (296 of it the
  compute buffers) never used shared memory over a 1,500-token reply (the process's shared GPU memory stayed at
  98 MB, the card still had 1 GB free) and fit 2,865 VRAM experts instead of 2,459 with 936 MB kept: 40.0 against
  38.7 tok/s.
  The compute buffers aren't all a GPU engine takes, though: CUDA's own memory pool, cuBLAS and the graphs it keeps
  grow as steps run, most of all in long prompts read in big steps (0.9.6). Qwen3.8 Flash-Next at a 256K context,
  read 4,096 tokens a step on an RTX 5090, measured 5.1 to 5.3 GB and needed about 6.0: with 5.1 kept, the first
  long prompt left 0 MB of the card free and read at 62 to 250 tok/s instead of 2,100 to 2,250, and a session of
  231 agent turns took 21.6 minutes instead of about 13. So on a CUDA card the first load of a kind (model,
  context, batch, split) runs one full prompt step of made-up tokens after the measured room is kept, and reads the
  card's free memory (`Model::check_room`). Out of room (it reads 0; a card that was merely full read 41 to 500
  MB and ran at full speed): it loads again with 0.9 GB more kept, tries once more, and notes the least this kind
  needs (`min <key>` in `<usage>.vram`, which later loads never keep less than, so a remembered amount can't shrink
  back under it). Under 256 MB left after that step, a little more is noted for the next fresh start (a real
  session's image turns and wider checks took up to 400 MB more than the made-up step). Enough room is noted too
  (`ok <key>`), and later loads skip the step. The same check runs after every
  real prompt step of 256 tokens or more, for memory other programs take from the card later: the server then loads
  the model again once it has had nothing to do for 2 seconds (between an agent's turns), at most twice a run. It
  never asks for more than 2 GB above what load measured: past that it is other programs filling the card, and it
  says so instead. Not on built-in graphics (they share the system's memory). `TIERLM_WARM=0`,
  `TIERLM_ROOM_CHECK=0`, `TIERLM_ROOM_LOG=1`.
  Other programs' VRAM is told apart from the model's own (0.9.8). Up to 0.9.7 a card that other programs filled
  after the load (a browser's video, a game, a second tierlm) read as this model needing more kept free, and the
  `min` note stayed for every later load with those programs long closed: on a 27B model that left 3 layers in RAM
  and replies about 30% slower from then on. ggml only reports a card's free memory, which every program moves; on
  Windows the system counts each program's share of each card (what Task Manager shows), and tierlm reads its own
  through DXGI (`process_vram_bytes`, gpumem.cpp). The card's used memory less tierlm's own is what other programs
  hold; what they took since the load is counted back in before anything is noted, from 512 MB up (a desktop's
  windows and a browser move their share by a few hundred MB on their own: an RTX 5090 with two monitors read 2.1
  to 2.5 GB). Programs that were already at work on the card as the model loaded don't show as a change; they show
  in Windows' budget for tierlm, which is the card less what the others hold: with a second tierlm's 12 GB model
  writing, a 27B model holding 24.6 GB saw its budget go from 30.0 to 17.5 GB. Holding 1 GB or more over the
  budget counts as theirs too (alone, a program never holds more than its budget). When they fill the card,
  tierlm says so once and nothing is noted or loaded again: Windows moves the idle program's memory off the card
  for the one at work, so replies and long prompts are slow only until the model's memory is back, and a load
  reads the card as free whatever the other program holds (loaded again, the model came back in the same layout
  15 s later). Where the system doesn't say (Linux), nothing is counted back, as in 0.9.7. Everywhere, a `min` note that asks for more than the model uses comes back down by itself:
  after a full-size prompt step, whatever is still free beyond the VRAM the placement couldn't fill and 656 MB of
  margin (the 256 MB the made-up step wants, plus the 400 MB a real session took over it) is taken off the note
  for the next load, never under what load itself measured. A load that finds a `min` note and no `ok` runs the
  made-up step once to check the note that way. Notes written by 0.9.7 and before correct themselves the same way.
  The image reader counts all of that kept room as taken (0.9.6): it goes on the card only when there is room for
  it beyond the room the chat model keeps, else its weights stay in RAM with the GPU helping. Right after a load most
  of the kept room still shows as free, and an image reader put there left a long prompt short of it (or a kernel
  couldn't load at all: "shared object initialization failed").

### Prompts with whole layers in RAM (0.9.7)

A dense model that doesn't fit is split by whole layers, and until 0.9.7 each RAM layer was pinned to the CPU, prompts
too. Now a prompt batch of `cold_offload_min_` tokens or more (128, or 512 on a 24 GB card), with the RAM layers'
weights pinned and one GPU, leaves a RAM layer's work to ggml's scheduler: the GPU does it, copying the weights over
and the layer's own memory (its cache, DeltaNet's running memory) in; whatever writes into a RAM tensor (the cache's
new rows, the updated memories) is placed with that tensor, so the updates land back in RAM, where the CPU reads them
for the reply. Qwen3.8-27B Q6_K on an RTX 5090 held to 12 GB (34 of 64 layers in RAM, 8 threads), a 1,739-token prompt:

| | prompt |
|---|---|
| RAM layers on the CPU (before 0.9.7, `TIERLM_LEND=0`) | 75 tok/s |
| only their products with weights handed to the GPU | 229 tok/s |
| all their work handed to the GPU | 1,421 tok/s |

With too little RAM to pin the RAM layers (pinning wants 8 GB to spare), they are lent from ordinary memory, copied at
the driver's staging speed, and kept in the file's layout rather than repacked for the CPU, since the GPU can't read a
repacked tensor. Before that change, Qwen3.8-27B Q8_0 on a 16 GB RTX 5080 with 31 GB of RAM read prompts at 20 tok/s.

All three answered the same question about the prompt with the same facts. On a 16 GB RTX 5080 (Qwen3.8-27B Q8_0, 35
layers in RAM) 0.9.6 read a 2,212-token prompt at 19 tok/s.

### Split context memory (0.9.8)

A dense model whose weights fit on the card but not together with its context memory (the attention layers' keys
and values) used to lose whole layers to the CPU, and every token then waited for the CPU's layers. Now the
placement first asks whether every layer fits without all of its context memory. If so, all weights go on the card,
the attention layers' keys and values go on it from the last layer down while they fit, and the rest are allocated
in pinned RAM (`Model::kv_stream_`, `kv_ram_`). Those layers still run on the card: ggml's scheduler copies their
keys and values over for each step, and the new rows written by the step land back in RAM with the tensor they
belong to. A short chat reads little of a long context's memory, so little is copied.

Chosen automatically (`model.cpp`, before placement), on CUDA only: always when little spills (at most 1.5 GB and
30% of the context memory); for more than that, only when the link from pinned RAM to the card measures 20 GB/s or
more (`link_gbs`: 64 MB copies until the speed stops rising, 0.4 to 2 s, the best kept for the run). A desktop's
PCIe 5 link measured 57 GB/s and the split won at every chat length with 70% streamed; an RTX 3070 laptop with 75%
streamed was 2.3× faster in short chats and 17 to 26% slower past 30,000 tokens, which is why a slow link keeps
the 0.9.7 layout. `LoadOptions::kv_split`: -1 automatic, 0 off (the Settings switch), 1 on and 2 off as **Find the
fastest settings** measured them (it loads both layouts and saves the winner as `context_split`). `/api/info` says
what was chosen and why (`kv_split_why`), how much is streamed and the staging area's size.

**The staging area.** Copied whole, a streamed layer's keys and values need room on the card for the whole context
of every connection (about 3× one layer's context memory with ggml's 16-bit copies for prompt steps: 7.5 GB of
working memory at 4 × 256K on a 27B model), which pushed layers back off the card. So when a layer's context for a
step is too much for whole attention (`kKvWholeMax`, 1.75 GB, an 8-bit or smaller cache counted 3 times; and never
under 131,072 cache rows), attention over the cache works through it in pieces (`kv_chunk_rows`: up to 32K rows, at
most 64 pieces): each piece is a flash attention over its rows, with its log-sum-exp taken from ggml's own operations
(the piece's scores s and softmax p: Σp·s − Σp·log p), and two pieces combine exactly: with d the difference of
their log-sum-exps, the result is o₂ + sigmoid(d)·(o₁ − o₂) and the new total max + log(1 + e^−|d|). A finite mask
(−30000 for −inf) keeps a piece that a token sees nothing of from 0/0; each piece has its own small mask input (a
view of one big mask is copied to the card at the big mask's stride, a whole mask a piece). Layers whose context
memory is on the card go in pieces under the same rule (ggml's GPU attention otherwise turns a whole 8-bit cache
into 16-bit copies for checks of 3 or more tokens: 2.1 GB a layer at 4 × 128K), combined on the card. A streamed
layer's pieces combine on the card too while its context for the step is 1.25 GB or less (`kKvStageWhole`: copied
whole, then worked through in pieces); above that (4 × 256K) the combining is pinned to the CPU, which cuts the
graph so ggml copies one piece at a time into the same small area, and the piece's own work is pinned to the card
(left to the scheduler it ran on the CPU, since its keys and values are views of RAM). Prompt steps are capped so a
piece's scores stay near 128 MB. Pieces cost a prompt several times whole attention's time (each piece's scores are
worked out a second time for its total), which is why one conversation up to 256K stays whole: Qwen3.8-27B Q8_K_L
at 256K on an RTX 5090 read a 136,567-token prompt at 1,742 tok/s whole, and answered three facts from its start,
middle and end; in pieces its steps past 131K rows ran at about 250 tok/s (cut on the CPU: 150), with the same
answers. Checked on the CPU with 256-row pieces against whole attention (llama, qwen2, qwen3, mixtral, gpt-oss,
Qwen3.5/3.8 with 8-bit and 5-bit caches, three conversations at once): within 4×10⁻⁶.
`TIERLM_KV_SPLIT`, `TIERLM_KV_CHUNK`, `TIERLM_LINK_GBS` in TOOLS.md.

## Hot experts (adaptive tiering)

A mixture-of-experts model picks a few experts per token, and some are picked far more than others: on real models a
handful per layer take most of the picks. With experts in RAM, VRAM left after attention, routers and the KV cache
used to hold whole expert layers. Now it holds the **most-used experts of any layer**:

1. **Learning.** Every prompt and reply adds the router's picks to a per-model count (n_layer x n_expert), saved in
   `tierlm-usage/` next to the settings file (counts only). Old habits fade: when the counts get large they're halved.
   **Find the fastest settings** learns from a short mixed text (writing, code, maths, translation) when nothing has
   been learned yet, then measures the result against whole expert layers.
2. **Placing.** At load, experts are ranked by count and added to VRAM until it's full (never-used ones last), so a
   layer can have all, some or none of its experts in VRAM.
3. **Computing a split layer.** Its expert tensors become two: the chosen experts in VRAM and the rest in RAM, each
   with one extra all-zero expert at the end. The router's picks are mapped into each part's own numbering (small
   lookup tables) and get weight 0 in the part that doesn't hold them, so the sum is the same as unsplit. A pick
   that lives in the other part has to point somewhere:
   - **On the CPU** (the RAM part, a few tokens at a time) it gets id -1, which the CPU skips (a small change to
     ggml, see [GGML_CHANGES.md](GGML_CHANGES.md)), so the CPU computes only the experts that are in RAM.
   - **On a GPU** (the VRAM part, and the RAM part for prompts, which ggml hands to the GPU from 32 tokens) GPU
     kernels need valid ids, and CUDA's also need each token's ids to be different. So such picks go to distinct
     experts of that part that the token didn't pick, with weight 0 (a small CPU op, `distinct_ids`). Each part
     therefore holds at least as many experts as a token picks.

   The lookups, the weights and the RAM part run on the CPU and the VRAM part on the GPU, so the work changes device
   twice per layer, as before.
4. **Choosing.** It is off by default: on an RTX 3070 laptop with Qwen3.6-35B-A3B the VRAM experts did 71% of the
   expert work, but the plain split was still faster (33.3 against 29.7 tok/s), because the split adds copies and
   bookkeeping per layer. **Find the fastest settings** measures both and turns it on only where it wins.
   With the timing switch on (`TIERLM_PROFILE=1`) the server prints where each token's time goes.

The tests run every MoE model with made-up usage counts at many VRAM sizes, so layers end up whole, split or absent,
and compare with the reference (exact on the stand-in GPU).

### Reading a prompt with experts in RAM

ggml hands a batch of 32 tokens or more to the GPU even where the weights are in RAM (op offload): the weights are
copied to VRAM for that batch. With experts split between VRAM and RAM that meant copying every RAM expert of every
layer, for every batch, whatever its size: 28 GB for Flash-Next on the RTX 5090. Up to 0.8.6 a 39-token message
waited 1.4 s for it, and a long prompt was read at 154-168 tok/s.

Since 0.8.7 the CPU computes just the picks that are in RAM, as it does during a reply, unless the batch is big
enough for the copy to pay. Flash-Next IQ3_XXS on the RTX 5090 + Ryzen 9 9950X3D (12 threads, 64K context, the VRAM
experts serving 45-80% of the picks), prompt tokens per second:

| Prompt | GPU does the RAM experts (as before) | CPU does them |
|---|---|---|
| 39 tokens | 22-28 | **126-156** (55-61 for the first one after loading) |
| 121 tokens | 70 | **120-141** |
| 285 tokens | 182 | **367** |
| 505 tokens | 307 | **347-498** |
| 772 tokens, batches of 256 | 171 | **309-425** |
| 1,031 tokens, batches of 256 | 154-168 | **323-490** (slowest right after a change of subject) |
| 772 tokens, one batch of 1,024 | **386** | 305 |
| 1,031 tokens, one batch of 1,024 | 490 | 484 |

So the GPU takes the RAM experts' work only in batches of 512 tokens or more on a card with 24 GB or more, which
the default batch size of 256 never reaches; on smaller cards, not measured yet, from 128 tokens
(`TIERLM_COLD_OFFLOAD_MIN`). A bigger batch size (512, 1,024) with the GPU doing them is a little faster on long
prompts (a 1,035-token prompt at 545 tok/s) for 60 to 300 MB more VRAM to work in. Reply speed is the same either way, and so are the replies (the same text at temperature 0).

### Live hot experts (following the conversation)

The learned set describes the model's average use, but a conversation has its own: a coding session leans on
different experts than an email. With **Let the VRAM experts follow the conversation** (`live_experts` in
`/api/load`, also tried by **Find the fastest settings** as a fourth split mode), the VRAM experts keep changing
while the model runs:

- **Experts trade places.** An expert moving into VRAM takes the slot of the one it replaces, and that one goes
  into the RAM slot the newcomer left: three copies per expert tensor (the RAM slot to a buffer, the VRAM slot to the
  RAM slot, the buffer to the VRAM slot). The RAM part stays exactly the size of the fixed set's, so the mode needs
  no extra RAM and works on any PC that can load hot experts. (Up to 0.8.2 the RAM part held every expert, the VRAM
  ones twice, and the mode was turned off when RAM couldn't spare that: on a 64 GB PC with Qwen3.8 Flash-Next it
  never ran.) Each split layer keeps two maps, expert to VRAM slot and expert to RAM slot, and the lookup tables the
  graph reads change with them; an expert not in a part points at that part's zero expert.
- **Kept in the file's layout.** The RAM part stays in the model file's layout (not ggml's repacked one, which can't
  be read back), so each expert is one slice to copy.
- **Scores.** Each split layer keeps one score per expert. It starts from the learned counts (scaled so the busiest
  counts as about 3 recent picks; with nothing learned yet, every expert starts even, so live mode works from the
  first load). After every step each pick adds 1, and all scores fade by 3% per token, so the last few dozen tokens
  matter most.
- **Swapping.** After each step, the best-scoring expert in RAM replaces the worst-scoring one in VRAM if it
  clearly beats it (more than 1.3x its score + 0.5). Without that margin, two experts of about equal use would
  keep trading places. At most 2 swaps per layer per step (`TIERLM_LIVE_PER_LAYER`); each step starts at a different
  layer, so every layer gets its turn. The copy happens after the step's work has finished and under the device
  lock, so no running graph is reading the slot. The copies are queued on the GPU with one wait at the end of the
  step, not one per copy.
- **How much to move.** Moving costs time on every word, so each step may spend about 8% of a step's time on it
  (`TIERLM_LIVE_SHARE`), worked out from how long recent steps took and how fast recent moves went, at most 32 MB
  (`TIERLM_LIVE_MB`); a prompt, being a long step, may move up to that limit. Up to 0.8.3 the limit was a flat 32 MB
  per word, which on an RTX 3070 laptop spent a quarter of the time moving experts: on five subjects with
  Qwen3.6-35B-A3B (300 tokens each, no speculative decoding) that ran at 28.1 tok/s, slower than the fixed set's
  30.7. Measured budgets, in later runs on the same laptop: 4 MB per word 40.2 tok/s, 8 MB 40.5, 16 MB 38.4,
  against 35.7-38.4 for the fixed set; then the share of the step's time: 5% 40.5, 8% 40.7, 12% 40.6, fixed set
  38.0-38.4. On the RTX 5090 with Qwen3.8 Flash-Next (four subjects, 500 tokens each, two runs each): 8% of the
  time 38.8 and 38.8 tok/s with 0.9-1.1 s of moving per reply, 0.8.3's 32 MB per word 35.6 and 39.2 with 1.3-1.8 s,
  the fixed set 31.5 and 33.8.
- **A prompt on a new subject** (since 0.8.7). After a prompt batch the VRAM experts served poorly, as many
  experts move as pay, at once: nothing when they served 62% of the batch's picks or more, up to a quarter of a
  second when 45% or less (`TIERLM_LIVE_PROMPT_HIT`, `TIERLM_LIVE_PROMPT_MS`; 0 turns it off). The reply then starts
  with the prompt's experts in VRAM instead of catching up 8% of a step at a time. Flash-Next IQ3_XXS on the RTX
  5090 (4 guesses, 500-token replies, two runs each way): batches on the subject the experts suited were served
  65-82%, a new subject's 42-54%, and a burst moved about 750 experts in 250 ms. A 772-token contract after C#
  code: the reply at 83-90 tok/s instead of 77-82; a story after technical questions 52-53 instead of 46-49; the
  C# prompt the experts already suited, unchanged (76). The price: the next prompt back on the old subject found
  fewer of its experts (103-105 tok/s instead of 109-111). Over the seven prompts and replies of the test, 67.6-68.4 s
  instead of 69.4-70.0. A first version that moved experts after every prompt batch, whatever it was served, read
  prompts 1.2 s slower and won nothing on prompts the experts suited, so it was dropped.
- **Same answers.** Each pick is still computed in whichever part holds it, so the result equals the unsplit
  model, whichever experts are in VRAM at the time. The tests run every MoE model (and Qwen3.5/Qwen3-Next with
  speculation and saved conversations) with `TIERLM_LIVE_EAGER=1`, which swaps at every chance, and compare with the
  reference.
- **Watching it.** `/api/info` reports `live`: picks, picks served from VRAM, swaps and time spent copying. Model
  info shows the share served from VRAM, and the expert map's rings move as experts come and go.

Measured with four questions on different subjects (C++ templates, black holes, Ontario contract law, sourdough;
500 tokens each, temperature 0), against the fixed set learned mostly from stories:

| PC | Model | Fixed set | Following the conversation |
|---|---|---|---|
| RTX 5090 (32 GB), Ryzen 9 9950X3D, 64 GB DDR5-6000 | Qwen3.8 Flash-Next Q4_K_M (120 GB: attention and 7,260 of 24,576 experts in VRAM, the rest of the experts in RAM, the n-gram table on an NVMe drive) | 35.9 tok/s (31-43 by subject); VRAM experts did 35-69% of the expert work | 40.2 and 39.7 tok/s in two runs (38-41 by subject); 73-75% |
| RTX 3070 Laptop (8 GB), 32 GB DDR4-3200 | Qwen3.6-35B-A3B UD-Q3_K_XL (attention and the busiest experts in VRAM, the rest in RAM), 6 threads, 300 tokens each, five subjects | 25.7 tok/s; 28-48% | 32.2 tok/s; 58-76% |

Moving the experts cost about 1.2 s per 500-token reply on the RTX 5090 and 1.3-2.9 s per 300-token reply on the
laptop (0.8.3, before the budget became a share of each step's time, about 0.5 s on the laptop since), which is why
the fixed set can still win by a little on a subject it already suits (43.1 against 41.0 on black holes on the
5090). **Find the fastest settings** measures both, without letting its own test questions teach the fixed set,
with replies of at least 160 tokens, and with speculative decoding on the runner-up when it was within 15%.

This is our own design, inspired by the expert VRAM cache that landed in llama.cpp this autumn (`--moe-cache-mib`,
off by default there). The difference: theirs starts empty and fills from what's picked. Ours starts from what
tierlm learned about the model, adds a fading score with a swap margin, and trades places with the expert leaving
so nothing is held twice.

#### Trying the Gemma 4 mailbox and CUDA transfers

For a Gemma 4 MoE split across RAM and one CUDA GPU, turn on live hot experts and set
`TIERLM_MAILBOX=1` before starting tierlm. The router can then keep the per-expert down scale on the GPU.
Set `TIERLM_SCALE_CPU=1` to keep that scale on the CPU for comparison. The options below are independent.

| Option | What it changes |
|---|---|
| `TIERLM_MAILBOX_OUTPUTS=1` | When every layer posts its picks, read the original IDs from the completed mailboxes. Prompt lookup without a drafter can skip the hidden states. |
| `TIERLM_MAILBOX_FUSED=1` | Ask the CPU backend for `tierlm_gemma_moe_step` on single-token steps. This handles 2,816 by 704 GeGLU experts with Q5_K or Q6_K gate/up and Q8_0 down. Missing operation, unsupported weights or `TIERLM_MOE_FUSED=0` keep the ordinary graph. |
| `TIERLM_MAILBOX_HOT=1` | With a supporting CUDA backend, skip the input, weights and CPU result transfer when all the picks for a single token live on the GPU. The worker still acknowledges the IDs before any mailbox is reused. |
| `TIERLM_LIVE_DEVICE_STAGE=1` | Use one idle CUDA prompt slot to hold outgoing weights while uploading the incoming expert from pinned RAM. Use the existing staging path when the slots or compatible buffers are unavailable. |
| `TIERLM_LIVE_DUPLEX=1` | Enable device staging and use both slots to overlap uploads and downloads. CUDA events protect each slot and RAM source. Both queues finish before the next evaluation. Setting `TIERLM_LIVE_DEVICE_STAGE=0` disables both options. |
| `TIERLM_LIVE_RANK=1` | Rank exchanges across eligible Gemma layers by incoming score minus 1.3 times outgoing score. Only gains above 3 qualify. This affects placement and can change floating-point rounding. All requested experts still run. |

Ranking uses the existing byte limit (32 MiB by default) on ordinary decode steps. Set `TIERLM_LIVE_SHARE`
explicitly to retain the time-based allowance. `TIERLM_LIVE_MARGIN` sets the multiplier and
`TIERLM_LIVE_FLOOR` the minimum gain. Ranking applies with one or two exchanges allowed per layer.
Prompt bursts and `TIERLM_LIVE_EAGER=1` use the original selection order.

To check routing and swaps on CUDA, run `python tests/tiny_gemma4.py build/tierlm-logits mailbox`.
The small model uses floating-point experts. To check the quantized path, run a matching model with
`TIERLM_PROFILE=1` and look for `compact Gemma CPU kernel active` on the first eligible RAM pick.

## Long prompts with experts in RAM (0.9.1)

Measured with Qwen3.8 Flash-Next UD-IQ3_XXS on the RTX 5090 + Ryzen 9 9950X3D (64 GB DDR5-6000, Windows 11), 64K
context, 30 GB of experts in RAM, the Benchmark page's prompts. Three things held prompt reading at 460-550 tok/s
whatever the length:

- **Flash-Next's sparse attention (QSA) was chosen on the CPU.** Past its budget (2,048 tokens) each query scores every
  4-token block of the conversation with the indexer and keeps the best 512; that ran on the CPU in all 12 indexed
  layers, for every token of every batch, so each batch was slower than the one before (2K of a 32K prompt took 1.9 s
  at the start, 5 s at the end). Now the graph does it on the GPU: each indexed layer keeps its raw indexer keys in
  VRAM (16-bit, 3 KB a token for the 12 layers, counted with the context memory), makes the block keys (mean, norm,
  rotation), scores them (ReLU, summed over the indexer's heads), picks the best with `top_k`, and turns the pick into
  the attention mask: the causal mask, seen as [4, blocks, tokens], gets -inf on the blocks left out. One
  conversation whose cells are its positions, text only; otherwise (several conversations, images) the CPU's way, which
  `TIERLM_QSA_CPU=1` also forces. Checked against Hugging Face's own Flash-Next past the budget (`tests/tiny_flashnext.py`,
  qsa cases: the same logits to 2e-5). Replies after a long context gain too: 256 tokens after 35K of context, 36-40 tok/s
  before, 55 after.
- **The split experts' bookkeeping looked up the whole ranking.** Which part (VRAM or RAM) holds each pick, and where,
  was looked up on the CPU for all 512 experts of each token's ranking, then the top 10 used: now only the 10.
- **RAM weights in ordinary memory.** With a prompt batch of 512 or more, the GPU copies a layer's RAM experts over and
  does their work for the batch; from ordinary memory that copy runs at about 10 GB/s (3 s a 2,048-token batch). They now
  go in pinned memory when the GPU is CUDA and RAM has room (`TIERLM_PIN_WEIGHTS`), which also made the model load
  faster (50 s instead of 114) and the live VRAM experts' moves cheaper.

Prompt reading, tok/s (each run loads the model fresh; the live VRAM experts make runs vary by about 10%):

| Prompt | before, batch 256 | 0.9.1, batch 256 | 0.9.1, batch 2,048 |
|---|---|---|---|
| 2K | 548 | 892 | 1,204 |
| 8K | 523 | 890 | 1,209 |
| 16K | 507 | 900 | 1,191 |
| 32K | 460 | 854 | 1,105 |

A batch of 2,048 needs about 1.3 GB more working memory in VRAM (10,226 VRAM experts instead of 10,854). Batches of
4,096 were no faster per token (3.4 s each): the copy is no longer what limits it.

**Repacked RAM weights can't go to the GPU.** On x86, weights the CPU computes with are rearranged for its matrix
kernels (ggml's repack: MXFP4, Q4_0, Q4_K, IQ4_NL, Q2_K). The GPU can't read that layout, so ggml never hands their
work to it: gpt-oss-120b (14 of 36 expert layers in VRAM, 38 GB of experts in RAM) read every prompt on the CPU, at
about 240 tok/s whatever its length. When the RAM weights are pinned they now stay in the file's layout:

| gpt-oss-120b MXFP4, 64K context | 2K prompt | 8K | 16K | 32K | reply, 256 tokens | 2,048 tokens |
|---|---|---|---|---|---|---|
| repacked, on the CPU | 232 | 237 | 237 | 235 | 41.0 | 40.8 |
| pinned, the GPU's for batches of 512+ | 1,412 | 2,086 | 2,197 | 2,149 | 38.6 | 40.3 |

A short message stays on the CPU: ggml's CUDA engine takes whole RAM layers' work from 32 tokens
(`GGML_OP_OFFLOAD_MIN_BATCH`), copying all of them for the batch, so tierlm sets it to the size above (512 on a 24 GB
card or more, 128 otherwise) unless it's set. The prompt batch size defaults to "auto": 2,048 with pinned RAM weights,
256 otherwise.

**Streaming the RAM experts.** With the GPU doing a batch's RAM experts, ggml's scheduler copied each split layer's
RAM experts over just before the layer and the card waited for the copy. Timed batch by batch, Flash-Next's batches
took about 0.9 s plus 0.28 ms a token: the copy of 30 GB (about 30 GB/s on this PC) was most of a 2,048-token batch.
Now, on an NVIDIA card of 24 GB or more, the split layers' RAM experts go into one of two VRAM slots (the biggest
layer's, about 1 GB each) on a second queue of the card, the next layer's while this one computes. A layer's slot is
filled again for the layer two on once its RAM experts' result is made (an evaluation callback at that point); the card
waits on an event for a layer's copy only when it gets there. CUDA pads quantized tensors whose rows aren't a multiple
of 512 wide and its kernels read the padding expecting zeros; two layers share a slot with different layouts, so each
copy also zeroes its tensors' padding (without that, the reply came out as "!!!!"). Checked by the same 9.5K-token
prompt answered at temperature 0 with streaming on and off. With the copies hidden, bigger batches pay: the prompt batch
size's auto setting is 4,096 when streaming.

| Flash-Next UD-IQ3_XXS, 64K context | 2K prompt | 8K | 16K | 32K | reply, 256 tokens | 2,048 tokens | 256 after 35K |
|---|---|---|---|---|---|---|---|
| batch 2,048, copied before each layer | 1,357 | 1,447 | 1,482 | 1,452 | 44.4 | 63.4 | 45.8 |
| batch 4,096, streamed | 1,744 | 1,985 | 2,129 | 2,041 | 47.4 | 67.2 | 47.8 |
| auto (4,096, streamed), settings as a user has them | 1,705 | 2,077 | 2,260 | 2,201 | 47.9 | 66.8 | 46.8 |

(Replies vary by about ±15% from run to run with the live VRAM experts; the streamed setup keeps 8,478 experts in VRAM
against 9,529.) Batches of 8,192 were slower (5.5-8 s each): their working memory (6.4 GB) pushed 2,600 experts out of VRAM.

**Looped models (0.9.7).** The stream's turns are the visits of the streamed layers in the order they run, so a loop's
layers have one a pass (Inkling 2: 48 turns for 24 layers), each with its own slot tensors and padding. Before, a loop's
RAM experts were never handed to the GPU for a prompt (ggml keeps one GPU copy of a weight for the whole step, so all
the loop's would be in VRAM at once) and the CPU worked them out on every pass. Inkling 2's prompt steps are small (its
attention is worked out in the open: 256 tokens, 128 at 32K), so a looped model streams from 64 tokens, and on cards
under 24 GB too when the two slots are at most an eighth of the card. Inkling 2 Mini UD-Q8_K_XL held to 16 GB of an
RTX 5090 (8-12 GB of experts in RAM, 4 threads), a 2,082-token prompt:

| | a 256-token step | the request (prompt and a 60-token answer) |
|---|---|---|
| the CPU on every pass (0.9.6) | 3.1 s | 28.6 s |
| streamed, a pass at a time | 0.39 s | 4.7 s |
| all in VRAM, for comparison | 0.19 s | |

The same question about the prompt got the same facts back from all of them; replies ran 38-40 tok/s with the slots and
without.

**MXFP4 on Blackwell.** ggml's CUDA engine already multiplies MXFP4 weights by 4-bit activations with the RTX 50-series'
FP4 tensor cores (built for `120a`, which ggml's build picks for `120`). It is worth little here: the same gpt-oss-120b
32K prompt with 8-bit activations instead (`GGML_CUDA_MMQ_PREC=q8`) read at 2,057 tok/s against 2,125, because copying
the RAM experts is what limits it.

## Flash-Next deep in a long conversation (0.9.4)

Qwen3.8 Flash-Next UD-IQ3_XXS on the RTX 5090 + Ryzen 9 9950X3D (64 GB DDR5-6000, Windows 11), 256K context, KV cache
q8_0, 3 guesses a check. Past the attention budget three things cost a step more the longer the conversation was.

**Every block's key, every step.** The indexer's masks are made on the GPU from the blocks' keys (the mean of a
block's four raw keys, normed and rotated). The graph made all of them at each step: at 72K tokens, 18,000 blocks in
each of the 12 indexed layers. A block's key is final once its last token is in, so it is now kept, in the row of the
layer's raw keys that held its last token's (nothing reads that raw key again; a conversation cut back into the block
reads the token again, which writes it anew). A step makes the keys of the blocks its own tokens are in, from four rows
each, and the rest are read every fourth row. After a step that didn't go this way (within the budget, an image,
several conversations) or a restore, the rows are sent again from the host's copy (`Model::qsa_upload_blocks`).

**The whole cache behind a mask.** A query past the budget sees 2,048 positions and its own unfinished block. ggml's
attention can be told that (`ggml_flash_attn_ext_set_n_kv_max`) and then gathers those keys and values instead of
going through the cache. Whether that is faster depends on the step's size: up to 4 queries each gather their own;
more share one gather a tile of 8 queries, which loses to the mask until there are several tiles. `tierlm-attn-check`
measures it (a cache of the model's shape with masks like the indexer's; ms per layer, told / behind the mask):

| Step, tokens | 1 | 2 | 4 | 7 | 9 | 24 | 64 | 256 | 2,048 |
|---|---|---|---|---|---|---|---|---|---|
| 72K positions, q8_0 | 0.24 / 0.24 | 0.38 / 0.37 | 0.28 / 0.30 | 0.53 / 0.34 | 0.55 / 0.41 | 0.55 / 0.58 | 0.90 / 1.22 | 2.22 / 4.42 | 16.2 / 33.0 |
| 256K positions, q8_0 | 0.88 / 0.88 | 1.79 / 1.80 | 0.82 / 0.98 | 1.60 / 1.10 | 1.65 / 1.29 | 1.60 / 1.86 | 2.50 / 4.06 | 6.95 / 17.2 | 49.7 / 117.8 |
| 72K positions, f16 | 0.09 / 0.15 | 0.10 / 0.16 | 0.17 / 0.19 | 0.26 / 0.24 | 0.29 / 0.28 | 0.35 / 0.46 | 0.69 / 1.11 | 2.10 / 4.39 | 16.1 / 32.8 |

So tierlm tells it for steps of up to 4 tokens and from 24 (`TIERLM_QSA_SPARSE=1`: always, `=0`: never). (One and two
tokens beside a quantized cache go to ggml's vector kernel either way, which reads the cache as it is; from three, the
kernel first turns the whole cache into f16, which is most of what a small step costs at these depths.) The same tool
checks the result: the GPU's attention works in half precision, so told or masked it is parts in ten thousand of the
largest value from the exact result, which a lost position among 2,048 would not exceed. So every other head's query
is made to pick out the last position it sees while pointing as hard at one only its neighbour in the step sees: a
gather cut short, or a mask not applied query by query, then shows as an error the size of the result
(`TIERLM_ATTN_CHECK_BREAK=1` shows that it does).

**Ten plain ops for each stream mixer.** Flash-Next's residual stream is four copies of the width. Reading it for a
block (the mean over the copies of sigmoid(gate) x copy) was a sigmoid, a product, three sums and a scale; writing a
block's output back (copy + output x that copy's weight) a copy, a repeat, a product and a sum. ggml has one op for
each (`ggml_dsv4_hc_pre_gated`, `ggml_dsv4_hc_post`; CPU, CUDA, Vulkan), and the per-layer embedding's four
convolution taps, each copied and cast every step, are now turned once. That is 22 GPU kernels a layer fewer (a
4-token check was 9,126 graph nodes), with results bit for bit the same on the CPU. It shows how little the kernel
count matters once CUDA replays recorded graphs: a check's computing takes 38.1 ms instead of 38.6, a 24,258-token
prompt 10.75 s instead of 10.83.

Together, after a 72,074-token prompt: read at 2,019 tok/s (1,896 with the mask), then 200 tokens of code at 66.8
tok/s (59.6 with every key made each step and the gather at every size).

**What a check costs, and why more guesses don't pay.** `TIERLM_SPEC_TRACE` now gives each check's parts. A 4-token
check (3 guesses) in a fresh conversation: 35.8 ms, of which computing 31.4, reading the results 2.8, setting inputs
0.6. Each further token adds 5 to 8 ms, mostly the experts read from RAM (about 120 of a token's 480 picks at 75% in
VRAM, 2.09 MiB each, at the 42 GB/s the CPU gets through them). A reply's tokens cost 9 to 13 ms each overall, so a
guess beyond the third wins little even when it is kept, and what decides a reply's speed is the share of its picks
that VRAM holds: the same six replies ran at 77 tok/s on one start and at 69 on another, after a session of tool calls
and pictures had changed which experts VRAM started with. A check of
another size than the last is built and placed again (3.2 ms), and the first few-token check after a wide one also
computes about 6 ms slower. `TIERLM_PLAN_DIFF=1` shows the graph is the same to the GPU when it comes back (the same
tensors at the same places), except when the cache's span has grown by its step of 256 positions meanwhile: the mask
is then 512 bytes a token longer and the tensors after it have moved.

## Looped models (0.9.5)

A looped model runs layers [loop_lo, loop_hi) loop_passes times for every token (Inkling 2: 12 of 24 layers, 3
passes; SenseNova-Loop-9B: 24 of 32, 2 passes). The weights are read again on each pass, but every pass keeps its own
context memory: the first pass the layer's own, the later ones a slot each (`Model::loop_slots_`, a copy of the layer
with caches of its own: attention's keys and values, DeltaNet's running memory and convolution inputs, Inkling's
convolution inputs). The main graph runs the layers in the order they run, the later passes from their slots; the
slots' running memories are cleared, checkpointed, kept for guessing ahead and undone after a check like the layers'
own (undo points numbered after the layers). Files of both looped layouts count the visits rather than the layers and
store each layer once, under its first visit's number; loading folds the visits back onto the layers.

Guessing ahead: with a draft block (SenseNova-Loop has one) as for any model. Without one, a looped model can guess
with itself running one pass of its loop (`Model::set_loop_draft`): the first pass is the same as the whole model's,
so its caches are shared; the layers after the loop write theirs again when the guesses are checked. On Inkling 2 Mini
the guesses were about half right, but a guess costs half a step and a check of 4 tokens about 2.5 steps (8 GB laptop)
or 3 to 4 (RTX 5090, all in VRAM): 12 and 68 tok/s against 17 and 80 without. Find the fastest settings measures it.

SenseNova-Loop's mHC: in its looped layers the residual stream is 2 copies. Before attention and before the MLP, a
router reads both copies (normed together, f32 weights): the block's input is the copies weighted by sigmoid(pre),
and after the block the copies are mixed by a 2 x 2 matrix made doubly stochastic by 20 Sinkhorn steps and each gets
2 sigmoid(post) times the block's output. ggml's DeepSeek V4 hyper-connection ops do exactly this (its stream mixer
taking 2 streams since tierlm's change 6 to ggml), so the whole step stays on the GPU: 96 mixing matrices a token.

### Thinking off (0.9.7)

Inkling 2's template turns thinking off with "Thinking effort level: 0"; Mini opens a thinking block all the same, so
tierlm never picks that block's token with thinking off. Mini then sometimes wrote its reasoning into the answer
("The user is asking me to review code, but then says ..."). Its first word is a near-tie between answering and
reasoning, so small differences in the numbers decide it: with Mini UD-Q8_K_XL held to 16 GB of an RTX 5090, the first
request after each of 2 loads did it (its first word comes from the prompt step), the same request again didn't (from
a single-token step). Since 0.9.7 the model's turn starts with an empty thinking block, as Qwen's templates switch
thinking off: 3 loads, 2 requests each, all 6 answered straight away, and 0 of 12 other replies reasoned in the answer.
Thinking on is unchanged. `TIERLM_INK_EMPTY_THINK=0`: as before.

## Several conversations at once

With `LoadOptions::parallel` > 1 the model holds several conversations and `eval_seqs` advances any of them in one
step, so the weights are read once for all of them (where the gain comes from: one token's step is mostly reading
weights).

- **One cache, shared by position.** The KV cache has `max_ctx` places ("cells"). Each conversation takes cells as
  it grows, lowest free first, and gives them back when it ends or is cut short; a table records each cell's
  conversation and position. So a short chat holds little memory, and what one finishes the others can use at
  once (the benefit of vLLM's paged cache, without fixed pages). One conversation alone gets cells 0, 1, 2...: its
  positions, as before.
- **The mask keeps them apart.** Keys and values are written to their cells by index; each token's attention mask
  shows only its own conversation's cells up to its own position (sliding-window layers: only the last `n_swa` of
  those). Positions for RoPE are each conversation's own.
- **DeltaNet layers** (Qwen3.5, Qwen3-Next) keep one running memory per conversation. A batch is laid out
  conversation by conversation; the projections run once for all tokens, then the convolution and the memory
  update run per conversation with its own memory, and the outputs are joined again.
- **Each conversation's last token** gives its logits (picked out with one lookup).
- Conversation 0 is also what `eval`, `eval_ex`, speculative decoding, the MTP block and saved conversations use;
  saving and restoring copy its cells run by run, wherever they are.

Tested like everything else: `tierlm-logits --parallel 3` runs three conversations made from the same ids (one
through the one-conversation path, the others together, with a throwaway conversation leaving a hole in the cache,
then mixed steps of 1 and 3 tokens), and each must match the reference on its own, for every model family, split
between the stand-in GPU and RAM, with hot experts and live swapping. `tierlm-bench --parallel 1,2,4,8 ctx`
measures the total and per-conversation speed.

**In the server** (the **Connections** setting, `"connections"` in `/api/load`): the cache holds `ctx x connections`
cells and each connection is a slot (a conversation). Each reply still runs on its own thread with the same code as a
single reply (chat formats, tools, stop strings, sampling with its own random generator); only its model steps go
through a **batcher**: a thread that waits a moment (up to 3 ms) for every running reply to ask for its next step,
then computes them all in one `eval_seqs` and hands each its logits. A long prompt is fed 256 tokens per step, so a
new request doesn't stall the others' words. A reply takes the slot whose cache already holds the longest start of
its conversation. Replies take the engine lock shared (a model load takes it whole, so it waits for them), and one
free connection; the fair queue lets in as many as there are connections. Speculative decoding and the saved
conversations stay with single replies. **Find the fastest settings** measures 1, 2, 4… replies at once and
recommends the most that keeps the slowest reply at or above a floor (5 tok/s by default). Same answers: with greedy
sampling, four replies written at once came out identical to the same four written one at a time.

## Several GPUs

With `device` `auto` or `gpu`, every GPU of the same kind as the best one (the same engine: CUDA, Vulkan...) becomes
another VRAM tier, so one card that shows up under both CUDA and Vulkan isn't counted twice. Whole layers fill the
first GPU from the last layer backwards, then the next GPU, then RAM, each layer's ops pinned to its device. With
experts in RAM, each layer's attention, router and KV cache go on a GPU first (again filling one before the next),
then the experts: on their layer's GPU if it has room, else another GPU, else RAM. The tests run every model split
over two stand-in GPUs (ggml's RPC backend) and RAM at many memory sizes, and compare with the reference.

## CUDA graphs

ggml can record the GPU kernels of a graph once and replay them with a single launch, but its build option for this
(`GGML_CUDA_GRAPHS`) is off unless turned on, and a recording is only replayed while the graph's shapes and data
pointers stay the same. tierlm turns it on and keeps its graphs steady: the KV cache is written by index and read in
steps of 256 positions (above), and one-token steps, several-token steps and the MTP draft head are built in separate
memory so each keeps its own recording. Without it, a laptop RTX 3070 spent about 22 ms per token mostly launching
small jobs; with it, Qwen3.6-35B-A3B with experts in RAM went from 21.7 to 33.3 tok/s, with the same results.
Details: [GGML_CHANGES.md](GGML_CHANGES.md).

## Auto-tune

`/api/autotune` measures what only changes speed, one setting at a time in the order that matters most: the split
mode (a reload each), then CPU threads, then speculative decoding with 1 to 4 guesses. Since 0.5.1 each measurement
runs exactly what a chat runs: the chat's own reply code, in the model's chat format, with the chat's sampling
settings (temperature, top-k, top-p, min-p, repeat penalty), recording the experts used, answering two different
questions for about 3 seconds each. A fixed seed makes every setting answer the same way, so they are compared
fairly. Only the replies are timed. Threads and speculation only win by a clear margin (2-3%), so noise doesn't
pick them, and hot experts are kept on only if they measured fastest. With a draft layer, the VRAM-expert splits
(busiest, or following the conversation) within 15% of the winner without guessing are measured with guesses too:
guessing makes checks cheap only when most experts are in VRAM, so a split that lost without guessing can win with
it (0.8.5). Without a draft block, an MoE model whose experts are split tries guessing from its VRAM experts (3,
4 and 6 guesses; 0.9.0). The busiest-experts split is measured on a load that can follow the conversation, with
following held off (`Model::set_live_frozen`), and the following split right after, without loading again (0.9.0; a
big model takes minutes to load; `TIERLM_TUNE_SEPARATE=1` loads them separately to compare).

Since 0.9.8 a setting is measured where replies are really written (`measure_profile` in server.cpp), not on short
questions in an empty chat: a conversation of about 2,000 tokens (code to keep in mind, an answer), then a request
for code, timed for about 4 s, and the same with a request for plain text. Both matter: with speculative decoding
code is written faster than text, and a model writes slower the more conversation its attention reads (a model
whose context memory is partly in RAM most of all). A setting's number is the two together; one that runs under
half the best so far after its first span is dropped there. The winner is timed twice more, at the start of a chat
and (where prompts are read at 1,300 tok/s or more) 8,000 tokens in, so the result tells how the speed changes over
a chat from measurements only. Each span is timed as the chat times a reply (the same generate, sampling and
packing of each word), from its 9th token on, since a real reply's hundreds of tokens outweigh its first few.
Where prompts are read under 300 tok/s the conversation is 1,000 tokens, so reading it doesn't take longer than
the measuring. The page's note about a slow reply compares it with a line through the measured points at the
reply's own place in the chat. The **Benchmark** in the side menu still answers three short questions. (Before 0.5.1 it generated a fixed text greedily, which overstated chat speed by a quarter to a third;
part of that gap was the chat reading each layer's experts back from the GPU separately, now one read per token.)

## CPU and GPU at the same time

With plain experts in RAM there is little to overlap: in each layer the CPU's experts need the GPU's attention and
router, and the GPU's next layer needs the experts' result. With hot experts, a split layer's VRAM experts (and the
shared expert) run on the GPU while the CPU computes the RAM experts: the graph puts the GPU's work first, and our
change to ggml's scheduler (Change 3 in [GGML_CHANGES.md](GGML_CHANGES.md)) lets the CPU start without waiting for
the GPU to finish and batches the copies between them. Measured: +22-44% on an RTX 3070 laptop with Qwen3.6-35B-A3B,
+12% on an RTX 5080 with hot experts, about the same on an RTX 5090 (its GPU work is already short).
`TIERLM_OVERLAP=0` turns it off.

## Verification

There is no llama.cpp to compare against, so every piece is checked against an independent reference:

| Piece | Reference | Result |
|---|---|---|
| Tokenizer | Hugging Face's OLMoE tokenizer, 14 tricky strings | All exact; all decode back byte-for-byte |
| Pre-tokenizer | The reference split regex, ~3,000 random and edge-case strings | 0 mismatches |
| Model graph | Plain NumPy reference of each architecture on tiny random models (`tests/tiny_models.py`: Llama, Llama 3 with RoPE factors, Mixtral, Qwen2, Qwen3, Qwen3 MoE, OLMoE) | ~2e-6 relative with an f32 cache, including flash attention, grouped-query attention, the KV cache and 300-token batched prompts |
| Images (Qwen3.5 vision) | Hugging Face's own Qwen3_5ForConditionalGeneration (PyTorch) on a tiny random model (`tests/tiny_vision.py`) | Image words ~7e-7 relative; a model reading images ~1e-4 (the same as its text-only difference) |
| Hybrid Qwen3.5 | Plain NumPy implementation of Hugging Face's Qwen3_5 forward pass on a tiny random model written the way the converter writes it (`tests/tiny_qwen35.py`), also split between GPU and RAM | ~1e-5 relative with an f32 cache; deliberately wrong file conventions fail |
| Tokenizers without models | Small tokenizers trained with Hugging Face `tokenizers` and `sentencepiece` (`tests/trained_tokenizers.py`) | Exact token IDs for GPT-2, Llama 3 and Qwen2 splitting and SentencePiece |
| Splits | Every model split between one or two stand-in GPUs (ggml's RPC backend) and RAM at many VRAM sizes, by layers, by experts and with made-up hot-expert usage | Same results as unsplit (~1e-6 with an f32 cache) |
| DeepSeek V4 | NumPy version of Hugging Face's DeepseekV4 (itself checked against `transformers` to 5e-7) on a tiny random model (`tests/tiny_deepseek4.py`): whole prompt, one token at a time, saved and restored, guesses undone; also split over RPC, and on CUDA | ~2e-6 relative with an f32 cache (CPU); on an RTX 5090 (f16 cache) about 5e-4 one token at a time, and up to 3.6e-2 for a 120-token prompt read at once (within the test's limit; the cause isn't pinned down yet) |
| Gemma 3 and 4 | Hugging Face's own Gemma3ForCausalLM / Gemma4ForCausalLM on tiny random models (`tests/tiny_gemma3.py`, `tests/tiny_gemma4.py`), with GELU through the same 16-bit table ggml's CPU uses | Up to 7e-4 relative with an f32 cache (values a hair from a 16-bit rounding step in the GELU table); 5e-3 to 3e-2 with the f16 cache |
| Real model | "The capital of France is" | " Paris" at 62–64% on CPU and GPU |

## Design decisions so far

- **Own engine, not a llama.cpp fork or wrapper.** Only ggml's kernels are borrowed.
- **GGUF** as the model format: it covers almost every model on Hugging Face and carries the low-bit
  quantizations tiering depends on.
- **Native Windows Vulkan for Intel Arc**, not WSL's Vulkan-over-DirectX translation. Vulkan also runs on
  AMD and NVIDIA, so it doubles as a universal backend; NVIDIA cards will also get CUDA.
- **Not the NPU.** It is designed for small, fixed, low-power models; it shares the same memory bandwidth (so
  it would not generate faster), handles MoE's per-token routing poorly, and is invisible to WSL.
- **Correctness first**: every change is checked against the references above before it ships.

## What's next

1. **Fewer, larger GPU steps.** On fast GPUs a token's time is mostly the ~2,400 small GPU kernels it launches, not
   the arithmetic: fused kernels for DeltaNet, the expert path and Flash-Next's hyper-connections.
2. **CPU and GPU across layers**: today they overlap within a split layer; the next layer's attention could start
   while the CPU finishes the last one's RAM experts.
3. **Cheaper expert moves** for the experts that follow the conversation: copies on their own GPU stream, overlapped
   with the next step.
4. **Faster CPU expert multiplies.**
5. **Usage-based precision** (rarely used experts stored at lower precision) and **expert-aware speculation**.
6. **More families**: GLM, MiniMax, Phi, Gemma's images and audio, and more real-model tests (DeepSeek V4 Flash is in since 0.9.0, Gemma 3 and 4 since 0.9.1).
