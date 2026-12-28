// N0 host pieces: the family registry and the TensorTable adapter. No GPU, no files. Prints "N0 PASS" on success.
#include <cstdio>
#include <string>

#include "registry.h"
#include "tensor_table.h"

using namespace tlm;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {
struct Dummy final : Family {
    const char* name() const override { return "dummy"; }
    Status describe(const ModelInfo&, FamilyNeeds&) override { return Status::no(Code::NotSupported, "test"); }
    Status bind(Core&) override { return Status::good(); }
    Status record_decode(int, StreamH) override { return Status::good(); }
    void reset(int) override {}
    void accept(int, int, int) override {}
};
struct Other final : Family {
    const char* name() const override { return "other"; }
    Status describe(const ModelInfo&, FamilyNeeds&) override { return Status::good(); }
    Status bind(Core&) override { return Status::good(); }
    Status record_decode(int, StreamH) override { return Status::good(); }
    void reset(int) override {}
    void accept(int, int, int) override {}
};
std::unique_ptr<Family> make_dummy() { return std::make_unique<Dummy>(); }
std::unique_ptr<Family> make_other() { return std::make_unique<Other>(); }
FamilyEntry reg("test_arch_static", &make_dummy);
} // namespace

int main() {
    // registry
    CHECK(has_family("test_arch_static"));            // registered at static start
    CHECK(!has_family("llama"));                       // nothing real is registered in this build
    CHECK(make_family("llama") == nullptr);
    CHECK(add_family("test_arch", &make_dummy));
    CHECK(!add_family("test_arch", &make_other));      // second registration refused, first kept
    CHECK(!add_family("", &make_dummy) && !add_family(nullptr, &make_dummy) && !add_family("x", nullptr));
    register_family("test_arch2", &make_other);
    auto f = make_family("test_arch");
    CHECK(f && std::string(f->name()) == "dummy");
    auto g = make_family("test_arch2");
    CHECK(g && std::string(g->name()) == "other");
    CHECK(family_names() == (std::vector<std::string>{"test_arch", "test_arch2", "test_arch_static"}));

    // names -> layer, role
    CHECK(layer_of_name("blk.12.attn_q.weight") == 12);
    CHECK(layer_of_name("blk.x.attn_q.weight") == -1 && layer_of_name("token_embd.weight") == -1 && layer_of_name("blk.3") == -1);
    CHECK(role_of_name("token_embd.weight") == Role::Embedding);
    CHECK(role_of_name("output.weight") == Role::Output);
    CHECK(role_of_name("output_norm.weight") == Role::Norm);
    CHECK(role_of_name("blk.0.attn_norm.weight") == Role::Norm);
    CHECK(role_of_name("blk.0.attn_qkv.weight") == Role::Attention);
    CHECK(role_of_name("blk.0.ssm_out.weight") == Role::Recurrent);
    CHECK(role_of_name("blk.0.ffn_gate_inp.weight") == Role::Router);
    CHECK(role_of_name("blk.0.ffn_up_exps.weight") == Role::Expert);
    CHECK(role_of_name("blk.0.ffn_down_shexp.weight") == Role::SharedExpert);
    CHECK(role_of_name("blk.0.ffn_down.weight") == Role::DenseFfn);
    CHECK(role_of_name("blk.40.nextn.eh_proj.weight") == Role::Draft);

    // the table
    PlacedTensorTable t;
    TensorDesc a; a.name = "token_embd.weight"; a.n_dims = 2; a.ne[0] = 64; a.ne[1] = 100; a.type = a.file_type = T_Q8_0;
    a.home = Home::Ram; a.bytes = 6800;
    TensorDesc b; b.name = "blk.1.ffn_up_exps.weight"; b.n_dims = 3; b.ne[0] = 64; b.ne[1] = 32; b.ne[2] = 8;
    b.type = b.file_type = T_Q4_K; b.home = Home::Split; b.device = 0; b.bytes = 150994944;
    CHECK(t.add(a).ok());
    CHECK(t.add(b).ok());
    CHECK(!t.add(a).ok());                             // duplicate
    CHECK(t.count() == 2 && t.at(0).name == "token_embd.weight");
    CHECK(t.find("nope") == nullptr);
    const TensorDesc* e = t.layer(1, "ffn_up_exps.weight");
    CHECK(e && e->layer == 1 && e->role == Role::Expert && e->is_expert_stack());
    CHECK(t.find("token_embd.weight")->layer == -1 && t.find("token_embd.weight")->role == Role::Embedding);
    const auto lines = t.placement_lines();
    CHECK(lines.size() == 2);
    CHECK(lines[0] == "home tensor token_embd.weight ram device -1 pinned 0 layout file file_type 8 type 8 bytes 6800");
    CHECK(lines[1] == "home tensor blk.1.ffn_up_exps.weight split device 0 pinned 0 layout file file_type 12 type 12 bytes 150994944");
    t.clear();
    CHECK(t.count() == 0 && t.find("token_embd.weight") == nullptr);

    std::printf(fails ? "N0 FAIL (%d)\n" : "N0 PASS\n", fails);
    return fails ? 1 : 0;
}
