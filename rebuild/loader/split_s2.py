#!/usr/bin/env python3
"""S2 (rebuild/contracts/SPLIT_PLAN.md): Model::load_once into Model::LoadState and one member function per section.

Mechanical, from src/model/load.cpp as of d1ed5db (git show d1ed5db:src/model/load.cpp > base.cpp):
  split_s2.py base.cpp N > src/model/load.cpp
N = 0: LoadState holds the locals that more than one section uses (found with clang's AST: rebuild/loader/README.md),
       the whole body is LoadState::run(). N = 1..13: the first N sections are their own member functions.
Function bodies are not edited apart from: declarations of the shared locals become members (an initialised one
becomes an assignment on its own line; references and the device/max_ctx copies are bound in the constructor),
and `return m;` moves to load_once.
"""
import sys

base = open(sys.argv[1]).read().split('\n')
N = int(sys.argv[2])
L = lambda n: base[n - 1]          # 1-based

FN0, FN1 = 732, 3821               # "std::unique_ptr<Model> Model::load_once(...) {" ... "}"
assert L(FN0).startswith('std::unique_ptr<Model> Model::load_once(') and L(FN1) == '}' and L(3820) == '    return m;'

# sections: (member function, first line, what)
SECS = [
    ('sec_devices',   736, 'pick the device(s), CPU backend, cold-offload threshold'),
    ('sec_headers',   798, 'read the GGUF headers of every part; bf16_q8 setup'),
    ('sec_hparams',   889, 'metadata helpers, hyperparameters of every family, MLA/Inkling load-time plans'),
    ('sec_drafters', 1586, 'MTP companion file, DFlash drafter tensors, shape checks'),
    ('sec_placement', 1730, 'tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs'),
    ('sec_ssd',      2248, 'the SSD tier: what goes to the drive'),
    ('sec_alloc',    2415, 'buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place'),
    ('sec_read',     2765, 'read every tensor from the file(s) into place'),
    ('sec_rearrange', 2893, 'MLA rearrangement'),
    ('sec_bind',     2950, 'bind global tensors and every layer; MTP block; loops'),
    ('sec_kv',       3595, 'the KV cache'),
    ('sec_sched',    3622, 'graph size, flash attention, scheduler, streaming, batch sizes'),
    ('sec_reserve',  3720, 'DFlash weights, compute memory reserve, draft plans'),
]
END = 3820                         # the "return m;" line

# shared locals -> (member declaration, what replaces the original line(s); None = removed)
MEMBERS = []                       # in the original declaration order
REPL = {}
def mem(decl, line=None, repl=None, *, lines=()):
    MEMBERS.append(decl)
    if line is not None:
        REPL[line] = repl
    for l in lines:
        REPL[l] = None

def assign(line, old, new):
    s = L(line)
    assert old in s, (line, old, s)
    return s.replace(old, new, 1)

mem('const std::string& path;')
mem('const LoadOptions& opt;')
mem('std::unique_ptr<Model> m;', 733, None)
mem('const std::string& device;', 734, None)
mem('const int max_ctx;', 735, None)
mem('SplitInfo split;', 800, assign(800, 'const SplitInfo split = ', 'split = '))
TYPES_AT = {}
TYPES_AT[803] = L(803)
mem('std::vector<Source> sources;', 804, None)
mem('gguf_context* g = nullptr;                                     // part 1: the model\'s settings', 805, None)
mem('std::unique_ptr<gguf_context, void (*)(gguf_context*)> g_owner{nullptr, gguf_free};', 835,
    assign(835, 'std::unique_ptr<gguf_context, void (*)(gguf_context*)> g_owner(g, gguf_free);', 'g_owner.reset(g);'))
mem('std::set<const ggml_tensor*> bf16_conv;', 838, None)
mem('void (*bf16_to_q8)(const ggml_tensor* t, const char* src, char* dst) = nullptr;', 874, assign(874, 'auto bf16_to_q8 = ', 'bf16_to_q8 = '))
mem('std::string arch;', 917, assign(917, 'const std::string arch = ', 'arch = '))
mem('Hparams& hp;', 926, None)
for l in (1213,): TYPES_AT[l] = L(l)
mem('std::vector<MlaDerive> mla_derive;', 1214, None)
mem('std::set<const ggml_tensor*> skip_load;                        // in the file but not loaded (rearranged instead)', 1215, None)
TYPES_AT[1220] = L(1220)
mem('std::vector<InkPack> ink_packs;', 1221, None)
mem('std::vector<std::string> paths;', 1593, assign(1593, 'std::vector<std::string> paths = ', 'paths = '))
mem('bool opt_mtp = false;', 1651, assign(1651, 'const bool opt_mtp = ', 'opt_mtp = '))
mem('bool want_mtp = false;', 1731, assign(1731, 'const bool want_mtp = ', 'want_mtp = '))
mem('int nl_all = 0;', 1733, assign(1733, 'const int nl_all = ', 'nl_all = '))
mem('std::function<bool(int)> ring_il;', 1786, assign(1786, 'auto ring_il = ', 'ring_il = '))
mem('std::function<size_t(int)> layer_mem;', 1790, assign(1790, 'auto layer_mem = ', 'layer_mem = '))
mem('bool kv_ram_all = false;', 1823, assign(1823, 'bool kv_ram_all = ', 'kv_ram_all = '))
mem('std::function<size_t(int)> kv_part;', 1838, assign(1838, 'auto kv_part = ', 'kv_part = '))
mem('int G = 0;', 1851, assign(1851, 'const int G = ', 'G = '))
mem('ggml_backend_buffer_type_t cpu_buft = nullptr;', 1853, assign(1853, 'ggml_backend_buffer_type_t cpu_buft = ', 'cpu_buft = '))
mem('std::vector<ggml_backend_buffer_type_t> bufts;', 1854,
    assign(1854, 'std::vector<ggml_backend_buffer_type_t> bufts(G);', 'bufts = std::vector<ggml_backend_buffer_type_t>(G);'))
mem('size_t igpu_taken = 0;', 1861, None)
mem('std::vector<ggml_tensor*> on_cpu;', 1947, assign(1947, 'std::vector<ggml_tensor*> on_gpu, on_cpu;', 'std::vector<ggml_tensor*> on_gpu;'))
mem('std::vector<bool> kv_gpu;', 1948, assign(1948, 'std::vector<bool> kv_gpu(nl_all, false);', 'kv_gpu = std::vector<bool>(nl_all, false);'))
mem('std::vector<std::vector<ggml_tensor*>> on_dev;       // per GPU', 1949,
    assign(1949, 'std::vector<std::vector<ggml_tensor*>> on_dev(G);       // per GPU', 'on_dev = std::vector<std::vector<ggml_tensor*>>(G);'))
for l in (1951, 1952, 1953, 1954, 1955, 1956, 1957, 1958, 1959, 1960): TYPES_AT[l] = L(l)
mem('std::map<int, HotLayer> hot_layers;', 1961, None)
mem('int E = 0;', 1962, assign(1962, 'const int E = ', 'E = '))
mem('std::vector<float> usage_env;                                     // tests: TIERLM_EXPERT_USAGE=<seed> makes up usage counts', 1963, None)
mem('const std::vector<float>& usage;', 1969, None)
mem('bool use_hot = false;', 1973, assign(1973, 'const bool use_hot = ', 'use_hot = '))
mem('bool live = false;', 1974, assign(1974, 'bool live = ', 'live = '))
mem('size_t lend_gran = 0;', 1976, None)
mem('ggml_backend_buffer_t (*lend_alloc)(int, size_t) = nullptr;', 1977, None)
mem('int lend_dev = 0;', 1978, None)
TYPES_AT[2000] = L(2000)
mem('std::vector<LendTh> lend_th;                                   // the VRAM parts laid out in the lent region', 2001, None)
mem('std::map<const ggml_tensor*, LendPart> lend_info;              // ... and where (bind_layer)', 2002, None)
mem('std::vector<std::vector<int>> hot_ids;', 2003,
    assign(2003, 'std::vector<std::vector<int>> hot_ids(hp.n_layer);', 'hot_ids = std::vector<std::vector<int>>(hp.n_layer);'))
mem('std::vector<ggml_tensor*> on_ssd;', 2255, None)
mem('std::vector<ggml_tensor*> cold_inplace;                 // split layers\' RAM parts read from the model file (RAM short)', 2256, None)
mem('std::set<const ggml_tensor*> ssd_set;', 2579,
    assign(2579, 'std::set<const ggml_tensor*> ssd_set(on_ssd.begin(), on_ssd.end());', 'ssd_set = std::set<const ggml_tensor*>(on_ssd.begin(), on_ssd.end());'))
mem('size_t copy_total = 0;                                   // bytes copied to the drive now (progress)', 2580, None)
mem('std::vector<std::ifstream> files;', 2766, None)
mem('int n_seq = 0;', 3597, assign(3597, 'const int n_seq = ', 'n_seq = '))
mem('std::vector<ggml_backend_t> backends;', 3636,
    assign(3636, 'std::vector<ggml_backend_t> backends(m->gpus_.begin(), m->gpus_.end());', 'backends = std::vector<ggml_backend_t>(m->gpus_.begin(), m->gpus_.end());'))
mem('int n_backends = 0;', 3638, assign(3638, 'const int n_backends = ', 'n_backends = '))
mem('bool offload = false;', 3656, assign(3656, 'const bool offload = ', 'offload = '))
mem('std::vector<ggml_backend_buffer_type_t> sched_bufts;', 3663, None)
for l in TYPES_AT: REPL[l] = None
# the struct-type comment lines 1951-1953 and 1955-1956 move with the types (they describe them)

out = base[:FN0 - 1]
# ---- the struct ----
o = out.append
o('// S2 (rebuild/contracts/SPLIT_PLAN.md): load_once\'s state, shared by its sections (one member function each). The')
o('// members are the locals that more than one section uses, in the order load_once declared them (so they are')
o('// destroyed in the same order); a section\'s own locals stay in its function.')
o('struct Model::LoadState {')
o('    LoadState(const std::string& path, const LoadOptions& opt)')
o('        : path(path), opt(opt), m(new Model()), device(opt.device), max_ctx(opt.max_ctx), hp(m->hp_),')
o('          usage(opt.expert_usage.empty() ? usage_env : opt.expert_usage) {}')
types = dict(TYPES_AT)
type_before = {'std::vector<Source> sources;': [803], 'std::vector<MlaDerive> mla_derive;': [1213],
               'std::vector<InkPack> ink_packs;': [1220],
               'std::map<int, HotLayer> hot_layers;': [1951, 1952, 1953, 1954, 1955, 1956, 1957, 1958, 1959, 1960],
               'std::vector<LendTh> lend_th;': [2000]}
for d in MEMBERS:
    for k, ls in type_before.items():
        if d.startswith(k):
            for l in ls: o(L(l))
    o('    ' + d)
o('')
names = [s[0] for s in SECS]
for i, (fn, first, what) in enumerate(SECS[:N]):
    o('    void %s();%s// %s' % (fn, ' ' * max(1, 18 - len(fn) - 3), what))
if N < len(SECS):
    o('    void run();          // the rest of load_once, not yet split into sections')
o('};')
o('')
o(L(FN0))
o('    LoadState st(path, opt);')
for fn, first, what in SECS[:N]:
    o('    st.%s();' % fn)
if N < len(SECS):
    o('    st.run();')
o('    return std::move(st.m);')
o('}')

def body(a, b):    # lines a..b-1, with replacements
    r = []
    for n in range(a, b):
        if n in REPL:
            if REPL[n] is not None: r.append(REPL[n])
        else:
            r.append(L(n))
    return r

bounds = [s[1] for s in SECS] + [END]
for i, (fn, first, what) in enumerate(SECS[:N]):
    o('')
    o('// ---- %s ----' % what)
    o('void Model::LoadState::%s() {' % fn)
    out.extend(body(first if i else 734, bounds[i + 1]))
    o('}')
if N < len(SECS):
    o('')
    o('void Model::LoadState::run() {')
    out.extend(body(bounds[N] if N else 734, END))
    o('}')
out.extend(base[FN1:])
sys.stdout.write('\n'.join(out))
