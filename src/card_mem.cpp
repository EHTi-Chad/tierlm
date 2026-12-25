// See card_mem.h.
#include "card_mem.h"

namespace tierlm {
namespace {

Mem* range_alloc(Device* d, size_t bytes) {
    auto* m = new Mem;
    if (!bytes || !d->card->reserve(bytes, m->region).ok()) { delete m; return nullptr; }
    m->kind = &d->mem; m->base = m->region.base; m->size = m->region.reserved; m->grows = true;
    return m;
}
bool range_commit(Mem* m, size_t off, size_t n) { return m && n && m->kind->dev->card->commit(m->region, off, n); }
size_t range_decommit(Mem* m, size_t off, size_t n) { return m ? m->kind->dev->card->decommit(m->region, off, n) : 0; }

} // namespace

CardMem card_mem(Queue* gpu) {
    CardMem m;
    m.dev = tmem::queue_device(gpu);
    if (!m.dev || !m.dev->card || !m.dev->card->info().vmm) return m;
    tlm::Region probe;                                                   // (the mapping unit, from the smallest range there is)
    if (!m.dev->card->reserve(1, probe).ok()) return m;
    m.granule = probe.granule;
    m.dev->card->release(probe);
    if (m.granule) { m.alloc = range_alloc; m.commit = range_commit; m.decommit = range_decommit; }
    return m;
}

} // namespace tierlm
