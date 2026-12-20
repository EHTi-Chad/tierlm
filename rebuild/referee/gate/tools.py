"""Running tierlm's command-line tools and reading what they print. Python standard library only.

Every run goes through run(): stdout to a file (the final logits are ~250K lines), stderr read line by line with the
time each line arrived. Speed is worked out from those times (see measure.py), never from the tools' own messages,
except tierlm-run, which times its own generation.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

from gguf_meta import control_tokens, read_kv

EXE = ".exe" if os.name == "nt" else ""


class RunResult:
    def __init__(self):
        self.rc = None
        self.stdout = ""
        self.stderr = []            # [(seconds since start, line)]
        self.t_exit = None          # seconds since start
        self.timed_out = False
        self.cmd = []

    def first_time(self, prefix):
        for t, line in self.stderr:
            if line.startswith(prefix):
                return t
        return None

    def first_line(self, prefix):
        for _, line in self.stderr:
            if line.startswith(prefix):
                return line
        return None

    def stderr_text(self):
        return "\n".join(l for _, l in self.stderr)


def run(cmd, env_add=None, timeout=1800, cwd=None, stdin_text=None, log=None):
    """Runs cmd (a list). env_add: variables added to this process's environment (a value of None removes one)."""
    env = dict(os.environ)
    for k, v in (env_add or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    res = RunResult()
    res.cmd = list(cmd)
    out = tempfile.TemporaryFile()
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                         env=env, cwd=cwd)

    def pump():
        for raw in iter(p.stderr.readline, b""):
            res.stderr.append((time.perf_counter() - t0, raw.decode("utf-8", errors="replace").rstrip("\r\n")))

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    if stdin_text is not None:
        try:
            p.stdin.write(stdin_text.encode("utf-8"))
            p.stdin.close()
        except OSError:
            pass
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        res.timed_out = True
        p.kill()
        p.wait()
    res.t_exit = time.perf_counter() - t0
    th.join(timeout=10)
    res.rc = p.returncode
    out.seek(0)
    res.stdout = out.read().decode("utf-8", errors="replace")
    out.close()
    if log is not None:
        log.write("\n$ %s\n" % " ".join(_q(c) for c in cmd))
        if env_add:
            log.write("  env: %s\n" % " ".join("%s=%s" % kv for kv in sorted(env_add.items())))
        log.write("  exit %s after %.2f s%s\n" % (res.rc, res.t_exit, " (TIMED OUT)" if res.timed_out else ""))
        for t, line in res.stderr[-60:]:
            log.write("  [%7.2f] %s\n" % (t, line))
        log.flush()
    return res


def _q(s):
    s = str(s)
    return '"%s"' % s if (" " in s or not s) else s


class Tools:
    """The tools of one build folder."""

    def __init__(self, bin_dir, log=None, timeout=1800):
        self.bin = bin_dir
        self.log = log
        self.timeout = timeout

    def exe(self, name):
        return os.path.join(self.bin, "tierlm-" + name + EXE)

    def have(self, name):
        return os.path.isfile(self.exe(name))

    def call(self, name, args, env=None, stdin_text=None, timeout=None):
        return run([self.exe(name)] + [str(a) for a in args], env, timeout or self.timeout, stdin_text=stdin_text, log=self.log)

    # ---- the chat template ----
    def qwen4_prompt(self, user_text, effort=""):
        """The prompt tierlm-server builds for one user message to a Qwen4 model (tools/qwen.h prompt4)."""
        req = [{"messages": [{"role": "user", "content": user_text}], "tools": [], "effort": effort}]
        r = self.call("chat-check", ["qwen4-prompt"], stdin_text=json.dumps(req), timeout=60)
        if r.rc != 0 or "\x01" not in r.stdout:
            raise RuntimeError("tierlm-chat-check qwen4-prompt failed: " + r.stderr_text()[-500:])
        return r.stdout.split("\x01")[0]

    def qwen4_detect(self, template):
        r = self.call("chat-check", ["qwen4-detect"], stdin_text=json.dumps([template]), timeout=60)
        return r.stdout.strip() == "1"

    # ---- tokenizing with the engine's own tokenizer ----
    def tokenize_plain(self, model, texts):
        """Token ids of each text (no control tokens parsed), by tierlm-tok-test: every case is given the wrong
        answer -1, so the tool prints what it got for each one ("  got:  <ids>")."""
        texts = list(texts)
        if not texts:
            return []
        fd, cases = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w", encoding="ascii") as f:
            for t in texts:
                f.write(t.encode("utf-8").hex() + "\t-1\n")
        try:
            r = self.call("tok-test", [model, cases], timeout=600)
        finally:
            os.unlink(cases)
        got = [l[len("  got:  "):] for l in r.stdout.splitlines() if l.startswith("  got:  ")]
        if len(got) != len(texts):
            raise RuntimeError("tierlm-tok-test printed %d results for %d texts (exit %s): %s" %
                               (len(got), len(texts), r.rc, (r.stdout + r.stderr_text())[-800:]))
        return [[int(x) for x in g.split()] for g in got]

    def tokenize_special_direct(self, model, text):
        """The ids of text with its control tokens parsed, by tierlm-logits itself (TIERLM_TEXT + TIERLM_TEXT_SPECIAL +
        TIERLM_IDS_ONLY: the GGUF's tokenizer only, no weights loaded). None if this build's tierlm-logits can't."""
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
        try:
            r = self.call("logits", [model, "0"], {"TIERLM_TEXT": path, "TIERLM_TEXT_SPECIAL": 1, "TIERLM_IDS_ONLY": 1}, timeout=600)
        finally:
            os.unlink(path)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        if r.rc != 0 or len(lines) != 1:
            return None
        try:
            return [int(x) for x in lines[0].split()]
        except ValueError:
            return None

    def tokenize_with_specials(self, model, text, meta=None):
        """As tierlm-server encodes a prompt (special tokens parsed): split at the control tokens, the pieces between
        them tokenized as plain text. (tokenize_special_direct does it in one call where the build can.)"""
        meta = meta or read_kv(model, want={"tokenizer.ggml.tokens", "tokenizer.ggml.token_type"})
        ctl = control_tokens(meta)
        order = sorted(ctl, key=len, reverse=True)
        first = {s[0] for s in order}
        pieces, i, start = [], 0, 0              # pieces: str (plain text) or int (a control token's id)
        while i < len(text):
            if text[i] in first:
                hit = next((s for s in order if text.startswith(s, i)), None)
                if hit:
                    if i > start:
                        pieces.append(text[start:i])
                    pieces.append(ctl[hit])
                    i += len(hit)
                    start = i
                    continue
            i += 1
        if start < len(text):
            pieces.append(text[start:])
        plain = [p for p in pieces if isinstance(p, str)]
        enc = iter(self.tokenize_plain(model, plain))
        ids = []
        for p in pieces:
            ids.extend([p] if isinstance(p, int) else next(enc))
        return ids, sum(1 for p in pieces if isinstance(p, int))


def write_ids(path, ids):
    with open(path, "w", encoding="ascii") as f:
        f.write(" ".join(str(i) for i in ids) + "\n")


def read_ids(path):
    with open(path, encoding="ascii") as f:
        return [int(x) for x in f.read().split()]


def parse_ids(stdout):
    """--gen / --gen-spec output: one id a line; a sampled reply (TIERLM_SAMPLE_RUNS): ids separated by commas."""
    out = []
    for l in re.split(r"[\s,]+", stdout):
        try:
            out.append(int(l))
        except ValueError:
            pass
    return out


TIME_LINE = re.compile(r"^time: (load|prompt|reply|steps)(?: (\d+) tokens)? ([\d.]+) s")


def parse_times(lines):
    """tierlm-logits's TIERLM_TIMING lines -> {"load": s, "prompt": (n, s), "reply": (n, s), "steps": (n, s)}."""
    out = {}
    for line in lines:
        m = TIME_LINE.match(line)
        if m:
            what, n, sec = m.group(1), m.group(2), float(m.group(3))
            out[what] = sec if what == "load" else (int(n or 0), sec)
    return out


def parse_context(lines):
    for line in lines:
        if line.startswith("context: "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def parse_routing(lines):
    """TIERLM_SHOW_ROUTING lines, "routing: e e e | e e e | ..." one a token -> [[set of experts per layer] per token]."""
    out = []
    for line in lines:
        if not line.startswith("routing:"):
            continue
        out.append([frozenset(int(x) for x in part.split() if int(x) >= 0) for part in line[len("routing:"):].split("|")])
    return out


GRAPH_LINE = re.compile(r"^graph: (\S+) tokens (\d+) nodes (\d+) hash ([0-9a-fA-F]+)")


def parse_graphs(lines):
    """TIERLM_GRAPH_HASH lines (TRACE_FORMAT.md, "G") -> sorted unique (kind, tokens, nodes, hash)."""
    return sorted({(m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).lower()) for m in (GRAPH_LINE.match(l) for l in lines) if m})


def parse_homes(lines):
    """TIERLM_SHOW_HOMES lines ("home ...", exact bytes) -> list of lines, in order."""
    return [l.rstrip() for l in lines if l.startswith("home ")]


def parse_step_traces(lines):
    """Trace lines from a --step run with TIERLM_STEP_MARK=1, grouped by position: a line's own "pos P" field when it has
    one, else the last "step-pos P" line before it. -> {pos: {name: (shape, sum, rms, [first numbers])}}."""
    out, pos = {}, None
    for line in lines:
        if line.startswith("step-pos "):
            try:
                pos = int(line.split()[1])
            except (IndexError, ValueError):
                pos = None
            continue
        if not line.startswith("trace "):
            continue
        rec = parse_trace([line])
        if not rec:
            continue
        name, shape, s, rms, last = rec[0]
        head = line.split("|")[0].split()
        p = pos
        if "pos" in head:
            try:
                p = int(head[head.index("pos") + 1])
            except (IndexError, ValueError):
                pass
        if p is None:
            continue
        out.setdefault(p, {})[name] = (shape, s, rms, last)
    return out


def parse_steptop(stdout):
    """TIERLM_STEP_TOP output: "t id:lp id:lp ..." a line -> [[(id, lp), ...] for each position t]."""
    rows = []
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        rows.append([(int(a), float(b)) for a, b in (p.split(":") for p in parts[1:])])
    return rows


def parse_floats(stdout):
    out = []
    for l in stdout.split():
        try:
            out.append(float(l))
        except ValueError:
            pass
    return out


def parse_trace(lines):
    """TIERLM_TRACE lines: "trace NAME [a,b,c] sum S rms R | last: x y z w" -> [(name, shape, sum, rms, [x..])]."""
    out = []
    for line in lines:
        if not line.startswith("trace "):
            continue
        try:
            head, last = line.split("| last:")
            f = head.split()
            name, shape = f[1], f[2]
            s = float(f[f.index("sum") + 1])
            rms = float(f[f.index("rms") + 1])
            out.append((name, shape, s, rms, [float(x) for x in last.split()]))
        except (ValueError, IndexError):
            continue
    return out


if __name__ == "__main__":
    # tools.py BIN MODEL "text": the ids tierlm-server would feed for that text as one Qwen4 user message
    t = Tools(sys.argv[1])
    txt = t.qwen4_prompt(sys.argv[3])
    ids, n = t.tokenize_with_specials(sys.argv[2], txt)
    print(repr(txt))
    print(len(ids), "tokens,", n, "control tokens:", ids)
