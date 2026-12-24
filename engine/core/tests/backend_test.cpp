// The card through tlm/backend.h: memory of each kind, copies, mapped memory growing, shrinking and lent in pieces. Needs a graphics card.
#include "tlm/backend.h"
#include <cstdio>
#include <cstring>
#include <vector>
using namespace tlm;
static int bad = 0;
static void ck(bool ok, const char * what) { std::printf("%-70s %s\n", what, ok ? "ok" : "FAILED"); bad += !ok; }
int main() {
    Backend * b = nullptr;
    Status s = open_backend(0, &b);
    if (!s.ok()) { std::printf("no card: %s\n", s.why.c_str()); return 1; }
    const DeviceInfo & d = b->info();
    std::printf("%s, arch %d, %d SMs, %zu of %zu MB free, mapped memory %d\n", d.name.c_str(), d.arch, d.sms, d.vram_free >> 20, d.vram_total >> 20, d.vmm);
    StreamH q;
    ck(b->stream(q).ok(), "a queue");
    const size_t N = (size_t) 64 << 20;
    void * dev = nullptr, * pin = nullptr, * map = nullptr;
    ck(b->alloc(MemKind::Device, N, &dev).ok() && b->alloc(MemKind::Pinned, N, &pin).ok() && b->alloc(MemKind::Mapped, 4096, &map).ok(), "memory of the three kinds");
    ck(b->device_alias(map) != nullptr, "the mapped kind has an address on the card");
    std::vector<unsigned char> back(N, 1);
    for (size_t i = 0; i < N; ++i) ((unsigned char *) pin)[i] = (unsigned char) (i * 7 + (i >> 12));
    ck(b->copy(q, dev, pin, N).ok() && b->copy(q, back.data(), dev, N).ok() && b->sync(q).ok() && !std::memcmp(back.data(), pin, N), "64 MB there and back, the same");
    EventH e;
    ck(b->event(e).ok() && b->record(e, q).ok() && b->sync(e).ok() && b->done(e), "an event");
    b->destroy(e);
    Region r;
    ck(b->reserve(N * 8, r).ok(), "512 MB of address space");
    if (r.impl) {
        const size_t g = r.granule;
        std::printf("granule %zu KB\n", g >> 10);
        b->refresh(); const size_t f0 = d.vram_free;
        ck(b->map(r, N).ok() && r.mapped == N, "its first 64 MB mapped");
        ck(!b->commit(r, g, g), "a part mapped twice is refused");
        ck(b->commit(r, N * 4, N) && b->commit(r, N * 5, N), "two pieces further on");
        b->refresh(); std::printf("free memory went down by %zu MB\n", (f0 - d.vram_free) >> 20);
        ck(f0 - d.vram_free >= 3 * N, "the card's free memory shows it");
        char * p = (char *) r.base;
        ck(b->copy(q, p + N * 5, pin, N).ok() && b->zero(q, p + N * 4, N).ok() && b->copy(q, back.data(), p + N * 5, N).ok() && b->sync(q).ok() && !std::memcmp(back.data(), pin, N), "written and read there");
        ck(b->decommit(r, N * 4, N) == N && r.mapped == 2 * N, "one of them given back");
        ck(b->commit(r, N * 4, N) && b->copy(q, back.data(), p + N * 5, N).ok() && b->sync(q).ok() && !std::memcmp(back.data(), pin, N), "taken again, its neighbour unharmed");
        ck(!b->commit(r, N * 8, g), "past the end is refused");
        b->release(r);
        b->refresh(); ck(d.vram_free + (4u << 20) >= f0, "all given back");
    } else std::printf("(no mapped memory on this card)\n");
    void * big = nullptr;
    ck(!b->alloc(MemKind::Device, d.vram_total * 4, &big).ok() && !big, "more than the card has: refused, no crash");
    b->free(MemKind::Device, dev); b->free(MemKind::Pinned, pin); b->free(MemKind::Mapped, map); b->destroy(q);
    std::printf(bad ? "BACKEND FAIL (%d)\n" : "BACKEND PASS\n", bad);
    return bad != 0;
}
