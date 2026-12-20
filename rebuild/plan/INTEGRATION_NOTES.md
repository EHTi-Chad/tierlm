# Integration notes (integrator's to-do when merging wave 2)

## Line f (w2-f, c908699): sampler moved to src/sampler.*
- Add src/sampler.cpp to tierlm_core (see rebuild/sampler-tests/CMAKE_CHANGES.md) or tierlm-server won't link.
- Follow-ups: src/speculate.cpp still has its own accept code (switch to accept_by_match / accept_by_ratio); tools/logits.cpp keeps a test-only sampler.
- Contract mismatches for line a to fix in contracts: top_k 0 means 1024 today (not "off"); 64 candidates too few; the RNG runs on across tokens, so a per-call seed can't reproduce it; add the accept step.
- The random draw is library-defined: the same seed gives different tokens on MSVC vs libstdc++ (pre-existing).
