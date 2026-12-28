"""gate-results.md and gate-results.json: one row per yardstick and candidate, accuracy before speed."""
import json
import os
import statistics

from overlap import table as overlap_table

# Yardstick -> (setup, reply mode). Y1-Y4: the 5090 (gate.bat); Y5: the 5080; Y6: the 3070 laptop; Y7: the RTX 2070 Super
# desktop (gate.sh); Y8: the AMD tester (gate.sh, ROCm). Y6 and Y7 are the same run on different PCs.
YARDSTICKS = {"Y1": ("nvfp4", "spec"), "Y2": ("nvfp4", "plain"), "Y3": ("q4kxl", "spec"), "Y4": ("q4kxl-16g", "spec"),
              "Y5": ("q4kxl-128k", "spec"), "Y6": ("q4km-ram", "spec"), "Y7": ("q4km-ram", "spec"), "Y8": ("q4km-128k-q8kv", "spec")}
SETUP_TEXT = {"nvfp4": "Qwen4-35B-A3B NVFP4 (NVIDIA)", "q4kxl": "Qwen4-35B-A3B UD-Q4_K_XL (Unsloth)",
              "q4kxl-16g": "Qwen4-35B-A3B UD-Q4_K_XL, VRAM limit", "q4kxl-128k": "Qwen4-35B-A3B UD-Q4_K_XL, 128K",
              "q4km-ram": "Qwen4-35B-A3B Q4_K_M, 32K, experts in RAM", "q4km-128k-q8kv": "Qwen4-35B-A3B Q4_K_M, 128K, 8-bit context memory"}


def _f(v, fmt="%.1f"):
    return "-" if v is None else fmt % v


def guess_stats(md):
    """From a mode's reps: guesses kept %, tokens a check (1 + accepted/steps, all reps' long runs together), ms a check
    (median of the reps)."""
    sp = md.get("spec") or []
    if not sp:
        return {}
    dr, ac, stp = sum(s["drafted"] for s in sp), sum(s["accepted"] for s in sp), sum(s["steps"] for s in sp)
    ms = [s["ms_per_check"] for s in sp if s.get("ms_per_check")]
    return {"guesses_kept_pct": 100.0 * ac / dr if dr else None, "tokens_per_check": 1.0 + ac / stp if stp else None,
            "ms_per_check": statistics.median(ms) if ms else None, "kept": ac, "drafted": dr, "checks": stp}


def build_rows(R):
    S = R["settings"]
    rows = []
    base_speed = {}
    for y in S["yardsticks"]:
        if y not in YARDSTICKS:
            continue
        setup, mode = YARDSTICKS[y]
        if setup not in R["setups"]:
            continue
        for c in R["candidates"]:
            cn = c["name"]
            acc = R["accuracy"].get(setup, {}).get(cn)
            sp = R["speed"].get(setup, {}).get(cn, {})
            md, pr = sp.get(mode, {}), sp.get("prompt", {})
            ids_ok = md.get("ids_check", {"pass": True})
            row = {"yardstick": y, "candidate": cn, "setup": setup, "mode": mode, "accuracy_pass": bool(acc and acc["pass"] and ids_ok["pass"]),
                   "accuracy_why": (acc or {}).get("why", "not checked") if not (acc and acc["pass"]) else ids_ok.get("why", ""),
                   "prompt_tps": None, "reply_tps": None, "ms_per_word": None, "spread_pct": None, "gates": {}}
            if row["accuracy_pass"] or cn == "baseline":
                if not row["accuracy_pass"]:
                    row["note"] = "baseline: accuracy findings (" + row["accuracy_why"] + "); speed shown because the baseline is the yardstick"
                row["prompt_tps"] = pr.get("median")
                row["reply_tps"] = md.get("median")
                row["spread_pct"] = max(md.get("spread_pct") or 0, pr.get("spread_pct") or 0)
                row["spread_reply_tps"] = md.get("spread_pct") or 0
                row["spread_prompt_tps"] = pr.get("spread_pct") or 0
                if row["reply_tps"]:
                    row["ms_per_word"] = 1000.0 / row["reply_tps"]
                row.update(guess_stats(md))
                row["timer"], row["context"] = md.get("timer"), md.get("context")
                sm = sp.get("sampled") if mode == "spec" else None
                if sm and sm.get("median"):
                    row["sampled_reply_tps"] = sm["median"]
                    row["sampled"] = guess_stats(sm)
                    if sm.get("nondeterministic"):
                        row["sampled_note"] = "the seeded sampled reply differed between reps"
                r256 = sp.get("run_256k")
                if r256 and r256.get("ok"):
                    row["run_256k_reply_tps"] = r256["reply_tps"]
                    row["run_256k_prompt_cold_tps"] = r256["prompt_cold_tps"]
                if md.get("nondeterministic"):
                    row["note"] = "the reply's ids differed between reps"
            else:
                row["withheld"] = "speed withheld: accuracy failed"
            g = row["gates"]
            g["accuracy"] = "PASS" if row["accuracy_pass"] else "FAIL"
            goal = (S.get("goals") or {}).get(y, {})
            for metric, key in (("prompt", "prompt_tps"), ("reply", "reply_tps")):
                if row[key] is not None and metric in goal:          # an absolute goal (PLAN: Y8 60 tok/s)
                    pct = 100.0 * row[key] / goal[metric]
                    row["goal_pct_" + metric] = pct
                    g["target_" + metric] = "PASS" if pct >= 100 else ("STOP" if pct < 50 else "BELOW")
            bas = S["basalt"].get(y, {})
            for metric, key in (("prompt", "prompt_tps"), ("reply", "reply_tps")):
                v = row[key]
                if v is None or metric not in bas:
                    continue
                pct = 100.0 * v / bas[metric]
                row["basalt_pct_" + metric] = pct
                if y == "Y1" and metric == "reply":
                    ok = v > S["y1_reply_target"]
                    g["target_reply"] = "PASS" if ok else ("STOP" if pct < 50 else "BELOW")
                else:
                    g["target_" + metric] = "PASS" if pct >= 75 else ("STOP" if pct < 50 else "BELOW")
            if cn == "baseline":
                base_speed[y] = row
            else:
                b = base_speed.get(y)
                for key in ("prompt_tps", "reply_tps"):
                    if b and b.get(key) and row.get(key):
                        ratio = row[key] / b[key]
                        tol = max(S["regress_tol_pct"], b.get("spread_" + key) or 0, row.get("spread_" + key) or 0) / 100.0
                        row["vs_baseline_" + key] = 100.0 * (ratio - 1)
                        g["no_regress_" + key.split("_")[0]] = "FAIL" if ratio < 1 - tol else "PASS"
            rows.append(row)
    R["rows"] = rows
    verdict = []
    for c in R["candidates"]:
        mine = [r for r in rows if r["candidate"] == c["name"]]
        if not mine:
            continue
        acc_fail = [r["yardstick"] for r in mine if not r["accuracy_pass"]]
        slower = [r["yardstick"] for r in mine if "FAIL" in (r["gates"].get("no_regress_prompt"), r["gates"].get("no_regress_reply"))]
        stops = [r["yardstick"] for r in mine if "STOP" in r["gates"].values()]
        if c["name"] == "baseline":
            s = "baseline: accuracy %s" % ("PASS (matches its reference)" if not acc_fail else "FAIL on " + ", ".join(acc_fail))
        elif acc_fail:
            s = "%s: REJECT (accuracy fails on %s)" % (c["name"], ", ".join(acc_fail))
        elif slower:
            s = "%s: REJECT (slower than the baseline on %s)" % (c["name"], ", ".join(slower))
        else:
            s = "%s: ACCEPT (accurate, never slower than the baseline)" % c["name"]
        if stops:
            s += "; below 50%% of Basalt on %s: stop and rethink" % ", ".join(stops)
        verdict.append(s)
    R["verdict"] = " | ".join(verdict)


def write(R, out_dir):
    with open(os.path.join(out_dir, "gate-results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=str)
    with open(os.path.join(out_dir, "gate-results.md"), "w", encoding="utf-8") as f:
        f.write(markdown(R))


def markdown(R):
    S = R["settings"]
    L = ["# tierlm gate results, %s" % R["started"], ""]
    if R.get("finished") is None:
        L += ["**Not finished** (this file is written as the gate goes; the last step it reached is below).", ""]
    if R.get("verdict"):
        L += ["**Verdict:** " + R["verdict"].replace(" | ", "  \n"), ""]
    if R["problems"]:
        L += ["## Problems", ""] + ["- " + p for p in R["problems"]] + [""]
    if R.get("rows"):
        L += ["## Yardsticks", "",
              "Reply: %d tokens after the first %d (greedy). Prompt: warm, ids %d-%d of a fixed text. Median of %d reps. "
              "Speed is shown only for a candidate that passed the accuracy check." % (
                  S["reply_tokens"], S["reply_short"], 0, 0, S["reps"]), ""]
        # (fill the prompt ids range from the first model)
        if R["models"]:
            m = next(iter(R["models"].values()))
            L[-2] = L[-2].replace("ids 0-0", "ids %d-%d" % (m.get("short_n", 0) + 1, m.get("long_n", 0)))
        L += ["| Yardstick | Candidate | Accuracy | Context | Prompt tok/s | Reply tok/s | ms/word | % of Basalt (prompt / reply) | vs baseline (prompt / reply) | Basalt target | 256K run reply tok/s |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in R["rows"]:
            g = r["gates"]
            tgt = " / ".join(v for k, v in g.items() if k.startswith("target_")) or "n/a"
            vs = "-" if r["candidate"] == "baseline" else "%s / %s" % (_f(r.get("vs_baseline_prompt_tps"), "%+.1f%%"), _f(r.get("vs_baseline_reply_tps"), "%+.1f%%"))
            if any(g.get(k) == "FAIL" for k in ("no_regress_prompt", "no_regress_reply")):
                vs += " **SLOWER**"
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s |" % (
                r["yardstick"], r["candidate"], "PASS" if r["accuracy_pass"] else "**FAIL**", _f(r.get("context"), "%d"),
                _f(r["prompt_tps"], "%.0f"), _f(r["reply_tps"]), _f(r["ms_per_word"], "%.2f"),
                _f(r.get("basalt_pct_prompt"), "%.0f%%"), _f(r.get("basalt_pct_reply"), "%.0f%%"), vs, tgt, _f(r.get("run_256k_reply_tps"))))
        L.append("")
        gl = [r for r in R["rows"] if r.get("tokens_per_check") is not None or r.get("sampled_reply_tps")]
        if gl:
            L += ["### Guessing", "",
                  "Tokens a check = 1 + accepted / steps (one check = one pass over a token and its guesses); ms a check = the warm "
                  "checks' time (long run minus short run) / their number. Sampled: seeded, temperature %s, top-k %s, top-p %s, seed %s "
                  "(Basalt's defaults for this model: temperature 1.0, top-k 20, top-p 0.95), not judged for accuracy or speed." % (
                      S["sample"]["TIERLM_SAMPLE_TEMP"], S["sample"]["TIERLM_SAMPLE_TOPK"], S["sample"]["TIERLM_SAMPLE_TOPP"],
                      S["sample"]["TIERLM_SAMPLE_SEED"]) if S.get("sample") else "", "",
                  "| Yardstick | Candidate | Reply | tok/s | Tokens a check | ms a check | Guesses kept | Timer |", "|---|---|---|---|---|---|---|---|"]
            for r in gl:
                if r.get("tokens_per_check") is not None:
                    L.append("| %s | %s | greedy | %s | %s | %s | %s | %s |" % (r["yardstick"], r["candidate"], _f(r["reply_tps"]),
                             _f(r.get("tokens_per_check"), "%.2f"), _f(r.get("ms_per_check"), "%.3f"), _f(r.get("guesses_kept_pct"), "%.0f%%"),
                             r.get("timer") or "-"))
                if r.get("sampled_reply_tps"):
                    g = r.get("sampled") or {}
                    L.append("| %s | %s | sampled | %s | %s | %s | %s | %s |" % (r["yardstick"], r["candidate"], _f(r["sampled_reply_tps"]),
                             _f(g.get("tokens_per_check"), "%.2f"), _f(g.get("ms_per_check"), "%.3f"), _f(g.get("guesses_kept_pct"), "%.0f%%"),
                             r.get("sampled_note") or ""))
            L.append("")
        if S.get("goals") and any(r["yardstick"] in S["goals"] for r in R["rows"]):
            L += ["Goals without a Basalt figure (PLAN.md): " + ", ".join("%s %s %.0f tok/s" % (y, m, v) for y, d in S["goals"].items()
                                                                          for m, v in d.items()) + "; PASS at the goal, under half = STOP.", ""]
        L += ["Basalt's figures (PLAN.md): Y1 prompt %.0f tok/s, Y1 reply %.0f tok/s, Y2 reply %.0f tok/s (published, to be re-measured). "
              "Targets: Y1 reply over %.0f tok/s; elsewhere 75%% of Basalt; under 50%% = stop and rethink. Basalt's Y1 used its own NVFP4 "
              "pack; tierlm's uses NVIDIA's NVFP4 GGUF." % (
                  S["basalt"]["Y1"]["prompt"], S["basalt"]["Y1"]["reply"], S["basalt"]["Y2"]["reply"], S["y1_reply_target"]), ""]
    if R["accuracy"]:
        L += ["## Accuracy", "",
              "Tolerances: near tie < %(tie_eps)g nats; mean log-prob change <= %(mean_dlp)g, largest <= %(max_dlp)g nats; "
              "prompt-path KL <= %(kl_max)g nats; trace RMS within %(trace_rms_rel)g." % S["tolerances"], "",
              "Check L (engine against ggml's graph per layer, decode steps): each vector within %g (max |difference| / max |ggml|), "
              "cosine >= %g for whole vectors, final-logit KL <= %g." % (S["tolerances"].get("layer_rel", 0.03), S["tolerances"].get("layer_cos", 0.999),
                                                                        S["tolerances"]["kl_max"]), "",
              "| Setup | Candidate | Reply ids | Steps: flips / mean / max change (nats) | Prompt KL | Trace worst | Check L | From the CPU reference: mean change / KL | Result |",
              "|---|---|---|---|---|---|---|---|---|"]
        for sname, d in R["accuracy"].items():
            for cn, a in d.items():
                g, s, fl, t = a.get("gen", {}), a.get("steptop", {}), a.get("final", {}), a.get("trace", {})
                vc = a.get("vs_cpu") or {}
                ly = a.get("layers")
                if not ly:
                    lys = "-"
                elif ly.get("skipped"):
                    lys = "skipped: " + ly["why"]
                else:
                    w = ly.get("worst") or {}
                    lys = "%s, worst %s %.2f%% at %s; KL %s" % ("PASS" if ly["pass"] else "**FAIL**", w.get("name", "-"), 100 * w.get("rel", 0),
                                                              w.get("pos", "-"), _f(ly.get("kl"), "%.1e")) + \
                        ("" if ly["pass"] else ": " + ly["why"]) + " (%s)" % ly.get("level", "")
                L.append("| %s | %s | %s | %s / %s / %s | %s | %s | %s | %s | %s |" % (
                    sname, cn + (" (2nd capture)" if a.get("from_capture") else ""), g.get("why", "-"), s.get("flips", "-"),
                    _f(s.get("mean_dlp"), "%.4f"), _f(s.get("max_dlp"), "%.4f"), _f(fl.get("kl"), "%.2e"),
                    "-" if t.get("skipped") or "worst_rms_rel" not in t else ("%.2f%%" % (100 * t["worst_rms_rel"]) + (" (%s)" % t["worst"] if t.get("worst") else "")),
                    lys,
                    "%s / %s" % (_f(vc.get("mean_dlp"), "%.4f"), _f(vc.get("kl"), "%.2e")) if vc else "-",
                    ("PASS" + (": " + a["why"] if "CPU" in a.get("why", "") else "")) if a["pass"] else "**FAIL**: " + a.get("why", "")))
        L.append("")
        for sname, st in R["setups"].items():
            ref = st.get("reference", {})
            fl = (ref.get("floor") or {})
            L.append("- %s: reference from commit %s, captured %s; run-to-run floor of the baseline: mean change %s, max %s, KL %s." % (
                sname, (ref.get("commit") or "?")[:10], ref.get("captured", "?"),
                _f(fl.get("steptop", {}).get("mean_dlp"), "%.4f"), _f(fl.get("steptop", {}).get("max_dlp"), "%.4f"),
                _f(fl.get("final", {}).get("kl"), "%.2e")))
        L.append("")
    stl = [(sn, cn, a["structure"]) for sn, d in R["accuracy"].items() for cn, a in d.items() if a.get("structure")]
    if stl:
        L += ["## Placement (P) and graphs (G) against the baseline", "",
              "P: placement report and every layer's home, exact bytes. G: the graphs recorded (TIERLM_GRAPH_HASH). Judged only for a "
              "candidate that declares them (candidates.txt, \"expect: P G\").", "",
              "| Setup | Candidate | P | G | Declared | Load s | Context | Result |", "|---|---|---|---|---|---|---|---|"]
        for sn, cn, x in stl:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (sn, cn, x["P"]["state"] + (": " + " ".join(x["P"].get("diff", [])[:2]) if x["P"].get("diff") else ""),
                     x["G"]["state"], " ".join(x.get("expect", [])) or "-", _f(x.get("load_s"), "%.1f"), _f(x.get("context"), "%d"),
                     "PASS" if x["pass"] else "**FAIL**: " + x["why"]))
        L.append("")
    if R.get("overlap"):
        L += ["## Expert overlap over the Y1 reply (baseline, greedy)", ""]
        for sn, ov in R["overlap"].items():
            L += ["%s: %s reply tokens." % (sn, ov.get("tokens", 0)), ""] + overlap_table(ov) + [""]
    if R["speed"]:
        L += ["## Speed detail", "", "| Setup | Candidate | What | Median | Reps | Spread | Notes |", "|---|---|---|---|---|---|---|"]
        for sname, d in R["speed"].items():
            for cn, modes in d.items():
                for what, m in modes.items():
                    if what == "run_256k":
                        L.append("| %s | %s | tierlm-run, %d context, plain | %s tok/s | 1 | - | cold prompt %s tok/s%s |" % (
                            sname, cn, S["ctx_256k"], _f(m.get("reply_tps")), _f(m.get("prompt_cold_tps"), "%.0f"), "" if m.get("ok") else " " + m.get("why", "")))
                        continue
                    reps = ", ".join(_f(x) for x in m.get("rates", []))
                    extra = []
                    if m.get("spec"):
                        g = guess_stats(m)
                        extra.append("guesses kept %d/%d, %.2f tokens a check, %s ms a check" % (g["kept"], g["drafted"], g["tokens_per_check"] or 0,
                                                                                             _f(g.get("ms_per_check"), "%.3f")))
                    if m.get("timer"):
                        extra.append("timer: " + m["timer"])
                    if m.get("ids_check") and not m["ids_check"]["pass"]:
                        extra.append("ids: " + m["ids_check"]["why"])
                    extra += sorted(set(m.get("notes", [])))[:2]
                    L.append("| %s | %s | %s | %s | %s | %s | %s |" % (sname, cn, what, _f(m.get("median")), reps,
                                                                    _f(m.get("spread_pct"), "%.1f%%"), "; ".join(extra)))
        L.append("")
    L += ["## Machine and build", ""]
    gs = R["machine"].get("gpu_start", {})
    for gpu in gs.get("gpus", []):
        L.append("- GPU: %s, driver %s (CUDA %s), %s MiB; at start %s C, SM %s MHz, %s" % (
            gpu["name"], gpu["driver"], gs.get("driver_cuda", "?"), gpu["mem_total_mib"], gpu["temp_c"], gpu["sm_clock_mhz"], gpu["pstate"]))
    for gpu in R["machine"].get("gpu_end", {}).get("gpus", []):
        L.append("- GPU at the end: %s C, SM %s MHz" % (gpu["temp_c"], gpu["sm_clock_mhz"]))
    h = R["machine"].get("host", {})
    L.append("- CPU: %s; RAM %s GiB%s; %s; Python %s" % (h.get("cpu"), h.get("ram_gib"), (" at %s MT/s" % h["ram_mts"]) if h.get("ram_mts") else "",
                                                     h.get("os"), R["machine"].get("python")))
    b = R["build"]
    L.append("- Build: %s (%s, %s%s), ggml %s; %s, CUDA toolkit %s, architectures %s; in %s" % (
        (b.get("commit") or "?")[:10], b.get("branch"), b.get("subject", ""), ", uncommitted changes" if b.get("dirty") else "",
        b.get("ggml"), b.get("CMAKE_BUILD_TYPE"), b.get("cuda_toolkit"), b.get("CMAKE_CUDA_ARCHITECTURES"), b.get("bin")))
    for k, m in R["models"].items():
        L.append("- Model %s: %s (%.2f GB, arch %s); Y1 prompt %d tokens (%d control); prompt text %d tokens%s" % (
            k, m["path"], m["sig"]["bytes"] / 1e9, m.get("arch"), m["y1_tokens"], m["y1_control_tokens"], m["long_n"],
            "; " + m["found"] if m.get("found") else "") + ("; tokenized by " + m["tokenized_by"] if m.get("tokenized_by") else ""))
    for sname, st in R["setups"].items():
        L.append("- Setup %s: %s; settings %s; guessing settings %s" % (
            sname, SETUP_TEXT.get(sname, sname) + (" %d MB" % st["vram_mb"] if st["vram_mb"] else ""),
            " ".join("%s=%s" % kv for kv in st["env"].items()) or "defaults", " ".join("%s=%s" % kv for kv in st["spec_env"].items())))
    L.append("- Candidates: " + "; ".join("%s (%s)%s" % (c["name"], " ".join("%s=%s" % kv for kv in c["env"].items()) or "no switches",
                                                         ": " + c["note"] if c["note"] else "") for c in R["candidates"]))
    L.append("")
    if R.get("fences"):
        fz = R["fences"]
        L += ["## Fences", ""]
        for fn in fz.get("fences", []):
            L.append("- %s: %d hits in code, %d in comments (%s)" % (fn["title"], fn["code_hits"], fn["comment_hits"],
                                                                    ", ".join("%s %d" % kv for kv in list(fn["by_dir"].items())[:6])))
            tmp = fn.get("temporary") or {}
            if tmp.get("hits"):
                L.append("  - WARNING: %d more under temporary exceptions (%s): %s" % (
                    tmp["hits"], ", ".join("%s %d" % kv for kv in tmp["by_file"].items()), "; ".join(tmp.get("why", []))))
        L.append("")
    if R.get("families"):
        L += ["## Model families (tiny models on this build's GPU)", "", "| Test | Families | Result |", "|---|---|---|"]
        for t in R["families"].get("tests", []):
            L.append("| %s | %s | %s |" % (t["test"], ", ".join(t["families"]), t["result"] + (" (%s)" % t["detail"] if t.get("detail") else "")))
        L.append("")
    if R.get("parity"):
        L += ["## Kernel parity", ""] + ["- %s: %s" % (k, "PASS" if v["pass"] else "FAIL or incomplete (see the file)") for k, v in R["parity"].items()] + [""]
    if R["notes"]:
        L += ["## Notes", ""] + ["- " + n for n in R["notes"]] + [""]
    L += ["## How these were measured", "",
          "- Accuracy first: every candidate's greedy reply, its token-by-token top-%d log-probs and its prompt-path logits are compared with a "
          "reference captured once from the baseline (README, \"Accuracy\"). A candidate that fails gets no speed figures." % S["top_k"],
          "- Speed comes from tierlm-logits (the Y1 prompt through Qwen4's chat template as tierlm-server builds it, ids from tierlm's own tokenizer), "
          "timed from the line it prints after loading to the end of the reply: long run minus short run, so loading and the first steps never count.",
          "- Context: every GPU run reserves the yardstick's context (TIERLM_CTX=%s; the 'Context' column is what the model reported). "
          "The CPU reference is sized to its run. %s" % (S.get("ctx"), "The tierlm-run column is an extra cross-check (plain replies, no chat template)."
                                                          if S.get("run_256k") else ""),
          "- Times: tierlm-logits's own steady clock (TIERLM_TIMING) where the build prints it, else when its lines arrive ('timer' in the speed detail).",
          "- Guessing (Y1, Y3, Y4): tierlm-logits --gen-spec with %s, which approximates tierlm-server's defaults (2 guesses for MoE, adaptive up "
          "to 8, prompt lookup with 3 matching tokens as the server)." % " ".join("%s=%s" % kv for kv in S["spec_env"].items()), ""]
    return "\n".join(L) + "\n"
