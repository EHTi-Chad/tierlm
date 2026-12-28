#!/usr/bin/env python3
"""The three fences of PLAN.md, checked by reading the source (Python standard library only):

  1. models    shared code never names a model           (allowed: families/ folders)
  2. os        only the platform folder uses OS calls     (allowed: src/platform/ only; PLAN: no engine/platform/)
               temporary exceptions until line j moves them to src/platform/: engine/core/os_map.* and engine/cpu's
               thread code. Their hits are counted apart, never fail --strict, and print a warning each run.
  3. gpu-api   only the kernel library's backend headers name CUDA or HIP
               (allowed: engine/kernels/backend/, and engine/gpu.h until it moves there)

    python fences.py [--root REPO] [--json] [--strict] [--show N]

What counts as "shared" is set in LAYOUT below, for the target layout (README "Target layout") and today's tree alike:
everything under src/ and engine/ outside the allowed folders. tools/ (the apps: server, chat formats) is reported
for information and never fails. Hits in code and in comments are counted apart; --strict fails (exit 1) on any hit in
code in a fenced folder (for when the new engine is meant to be clean; today it is a baseline count).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".hip", ".inl")
SCOPE = ["src", "engine"]          # fenced
INFO = ["tools"]                   # reported, never fenced
LAYOUT = {
    "models": ["engine/families/", "src/families/"],
    "os": ["src/platform/"],
    "gpu-api": ["engine/kernels/backend/", "engine/gpu.h"],
}
# Known OS code outside src/platform/ that is to move there (line j, S9). Reported as a warning, not a fence hit.
TEMPORARY = {
    "os": {"engine/core/os_map.": "line j moves os_map.* to src/platform/ (S9)",
           "engine/cpu/": "engine/cpu's thread code (pinning, worker threads) goes through src/platform/ once line j has it"},
}
TITLES = {"models": "1. shared code never names a model", "os": "2. only the platform folder uses OS calls",
          "gpu-api": "3. only the backend headers name CUDA or HIP"}

# Model families tierlm supports (PLAN rule 4) and the names their files and chat formats go by.
MODEL_RE = re.compile(r"(?i)(llama|mixtral|mistral|qwen|olmoe|flint|gpt[-_]?oss|deepseek|kimi|moonlight|gemma|inkling|"
                      r"sensenova|nemotron|nemochonk|\bglm|\bbert\b|nomic|harmony)")
OS_RE = re.compile(
    r"#\s*include\s*[<\"](windows\.h|winbase\.h|winnt\.h|io\.h|direct\.h|psapi\.h|processthreadsapi\.h|dxgi[^>\"]*|"
    r"unistd\.h|fcntl\.h|dlfcn\.h|pthread\.h|sched\.h|sys/[^>\"]+)[>\"]"
    r"|\b(CreateFile\w*|CreateFileMapping\w*|MapViewOfFile\w*|UnmapViewOfFile|VirtualAlloc\w*|VirtualFree|VirtualLock|"
    r"VirtualUnlock|GetProcAddress|LoadLibrary\w*|FreeLibrary|GetModuleHandle\w*|GetModuleFileName\w*|SetThreadAffinityMask|"
    r"SetThreadPriority|GetSystemInfo|GlobalMemoryStatusEx|GetLogicalProcessorInformation\w*|SetThreadExecutionState|"
    r"PrefetchVirtualMemory|CloseHandle|DeviceIoControl|mmap|munmap|madvise|posix_madvise|mlock|munlock|dlopen|dlsym|dlclose|"
    r"sysconf|sched_setaffinity|sched_getaffinity|pthread_\w+|readlink|_popen|popen)\s*\("
    r"|#\s*if(def|ndef)?\s*\(?\s*(defined\s*\(?\s*)?(_WIN32|_WIN64|__linux__|__APPLE__|__unix__)")
GPU_RES = [
    re.compile(r"(?i)\bcuda\w*"), re.compile(r"\bcu[A-Z][A-Za-z]\w*"), re.compile(r"(?i)\bcublas\w*"),
    re.compile(r"(?i)\bhip\w*"), re.compile(r"(?i)\brocm\w*"), re.compile(r"(?i)\b(roc|hip)blas\w*"),
    re.compile(r"\bnvrtc\w*"), re.compile(r"__(CUDA|HIP)\w*"), re.compile(r"#\s*include\s*[<\"](cuda|hip/|cublas|nvrtc)"),
]
PATTERNS = {"models": [MODEL_RE], "os": [OS_RE], "gpu-api": GPU_RES}


def split_code_comments(text):
    """Each line as (code, comment): C and C++ comments moved out, string and character literals left in the code."""
    code, com = [], []
    cur_c, cur_m = [], []
    i, n = 0, len(text)
    state = "code"                 # code | line | block | str | chr
    while i < n:
        ch = text[i]
        nx = text[i + 1] if i + 1 < n else ""
        if ch == "\n":
            code.append("".join(cur_c)); com.append("".join(cur_m))
            cur_c, cur_m = [], []
            if state == "line":
                state = "code"
            i += 1
            continue
        if state == "code":
            if ch == "/" and nx == "/":
                state = "line"; i += 2; continue
            if ch == "/" and nx == "*":
                state = "block"; i += 2; continue
            if ch == '"':
                state = "str"
            elif ch == "'":
                state = "chr"
            cur_c.append(ch)
        elif state in ("line", "block"):
            if state == "block" and ch == "*" and nx == "/":
                state = "code"; i += 2; continue
            cur_m.append(ch)
        else:                      # inside a literal
            cur_c.append(ch)
            if ch == "\\":
                if nx and nx != "\n":
                    cur_c.append(nx)
                i += 2
                continue
            if (state == "str" and ch == '"') or (state == "chr" and ch == "'"):
                state = "code"
        i += 1
    code.append("".join(cur_c)); com.append("".join(cur_m))
    return code, com


def files_under(root, tops):
    for top in tops:
        base = os.path.join(root, top)
        if os.path.isfile(base):
            yield top
            continue
        for d, _, fs in os.walk(base):
            for f in fs:
                if f.endswith(EXTS):
                    yield os.path.relpath(os.path.join(d, f), root).replace("\\", "/")


def allowed(rel, fence):
    return any(rel == a or rel.startswith(a) for a in LAYOUT[fence])


def temporary(rel, fence):
    """The temporary exception rel falls under for this fence, or None."""
    return next((k for k in TEMPORARY.get(fence, {}) if rel.startswith(k)), None)


def scan(root, show):
    out = {"root": root, "fences": []}
    texts = {}
    for rel in list(files_under(root, SCOPE)) + list(files_under(root, INFO)):
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            texts[rel] = split_code_comments(f.read())
    for fence, pats in PATTERNS.items():
        code_hits = com_hits = info_hits = 0
        temp = Counter()
        by_file = Counter()
        examples = []
        words = Counter()
        for rel, (code, com) in texts.items():
            info = any(rel.startswith(t + "/") for t in INFO)
            if not info and allowed(rel, fence):
                continue
            for ln, (c, m) in enumerate(zip(code, com), 1):
                hc = [x.group(0) for p in pats for x in p.finditer(c)]
                hm = [x.group(0) for p in pats for x in p.finditer(m)]
                if info:
                    info_hits += len(hc)
                    continue
                if hc and temporary(rel, fence):
                    temp[rel] += len(hc)
                    continue
                if hc:
                    code_hits += len(hc)
                    by_file[rel] += len(hc)
                    words.update(w.lower() for w in hc)
                    if len(examples) < show:
                        examples.append("%s:%d: %s" % (rel, ln, c.strip()[:140]))
                com_hits += len(hm)
        out["fences"].append({"fence": fence, "title": TITLES[fence], "allowed": LAYOUT[fence], "code_hits": code_hits,
                              "comment_hits": com_hits, "apps_hits": info_hits, "files": len(by_file),
                              "temporary": {"hits": sum(temp.values()), "by_file": dict(temp.most_common(12)),
                                            "why": sorted({TEMPORARY[fence][temporary(r, fence)] for r in temp})},
                              "by_dir": dict(by_file.most_common(12)), "top_words": dict(words.most_common(12)), "examples": examples})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--show", type=int, default=8)
    a = ap.parse_args()
    r = scan(a.root, a.show)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for f in r["fences"]:
            print("%s\n  allowed in: %s\n  hits in code: %d in %d files; in comments: %d; in tools/ (apps, not fenced): %d" % (
                f["title"], ", ".join(f["allowed"]), f["code_hits"], f["files"], f["comment_hits"], f["apps_hits"]))
            if f["by_dir"]:
                print("  most: " + ", ".join("%s %d" % kv for kv in f["by_dir"].items()))
                print("  words: " + ", ".join("%s %d" % kv for kv in f["top_words"].items()))
            for e in f["examples"]:
                print("    " + e)
            if f["temporary"]["hits"]:
                print("  WARNING: %d hits under temporary exceptions (not counted above): %s" % (
                    f["temporary"]["hits"], ", ".join("%s %d" % kv for kv in f["temporary"]["by_file"].items())))
                for w in f["temporary"]["why"]:
                    print("    to do: " + w)
            print()
    for f in r["fences"]:
        if f["temporary"]["hits"] and a.json:
            sys.stderr.write("fences: WARNING: %s: %d hits under temporary exceptions (%s)\n" % (
                f["fence"], f["temporary"]["hits"], ", ".join(f["temporary"]["by_file"])))
    if a.strict and any(f["code_hits"] for f in r["fences"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
