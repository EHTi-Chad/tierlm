# engine_setting.patch (for the integrator: src/ is not this line's to edit)

`git apply rebuild/web/engine_setting.patch` (applies to `rebuild` 248a3eb; touches src/model_api.h, src/model.h,
src/model/engine.inc, src/model/load.cpp, src/model_engine.cpp).

- `LoadOptions::engine_v2` (int, 0 = legacy default) and `engine_v2_drafter` (bool, true): the page's "Engine" setting
  per model load. `TIERLM_ENGINE` still wins when set (0, 1 or 2), so referee runs and tierlm-run are unchanged;
  `TIERLM_Q4X_MTP=0` / `TIERLM_Q4X_DFLASH=0` win over `engine_v2_drafter`.
- The free `engine_v2()` (reads the environment on every call) becomes the member `tlm_v2_`, set at load.
- `new_engine_families()`: `{"qwen4exp"}` in TIERLM_Q4X_ENGINE builds, empty otherwise. Add a family there when its
  hook is wired.
- `Model::engine_running()`: "new", "token", "graph" or "" (undecided before the first reply).
- `#define TIERLM_ENGINE_SETTING 1`: tools/server.cpp uses the above only when it's defined, so the server builds
  with or without the patch. Without it, the setting stays hidden and nothing changes.
- Device accept needs no src change: the server calls `Speculator::set_device_accept` (TIERLM_Q4X_ACCEPT still wins).

Verified: applies cleanly, CPU build (no TIERLM_Q4X_ENGINE) compiles and gives byte-identical API output. The
TIERLM_Q4X_ENGINE half was not compiled here (no CUDA): first CUDA build on the 5090 should confirm it, and that
choosing "New engine" logs "replies run the ggml-free qwen4exp step" without TIERLM_ENGINE set.
