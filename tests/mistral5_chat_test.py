"""Mistral 5 (NemoChonk) conversations against the model's own chat template.

tierlm writes Mistral 5's prompt itself (tools/mistral5.h). This renders the same conversations (the ones of
qwen_chat_test.py, and a few of Mistral's own cases) with the template from Unsloth's GGUF file through transformers'
Jinja renderer, at each reasoning effort, and checks that tierlm's prompt is the same, character for character. It
also checks how a raw reply is shown (thinking as <think>...</think>, tool calls as <tool_call>...</tool_call>).

  tests/mistral5-nemochonk.jinja  NemoChonk-Nano-95B-A7B-Preview, Unsloth's files (Mistral's tokenizer v15 template)

usage: python tests/mistral5_chat_test.py build/tierlm-chat-check
"""
import json, os, subprocess, sys
from transformers.utils.chat_template_utils import render_jinja_template

here = os.path.dirname(os.path.abspath(__file__))
exe = sys.argv[1] if len(sys.argv) > 1 else "build/tierlm-chat-check"
src = open(os.path.join(here, "qwen_chat_test.py"), encoding="utf-8").read()
exec(src[src.index("TOOLS = "):src.index("# (what tierlm is told")])      # TOOLS, call(), SYS, PIC, CASES
CASES = {k: v for k, v in CASES.items() if k != "content in parts, an image"}   # (images: with the vision file, later)
CASES["consecutive user messages"] = dict(messages=[{"role": "user", "content": "first"}, {"role": "user", "content": "second"}])
CASES["trailing spaces in an answer"] = dict(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!   "},
                                                       {"role": "user", "content": "more"}])
CASES["consecutive answers"] = dict(messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "one  "},
                                              {"role": "assistant", "content": "two  "}, {"role": "user", "content": "more"}])
CASES["results out of order, one without an id"] = dict(messages=[{"role": "user", "content": "both"},
    {"role": "assistant", "content": "Both:", "tool_calls": [call("bash", {"command": "ls"}), call("read", {"path": "x"}, "c2")]},
    {"role": "tool", "tool_call_id": "c2", "content": "two"}, {"role": "tool", "content": "orphan"},
    {"role": "tool", "tool_call_id": "c1", "content": "one"}], tools=TOOLS)
CASES["thinking shown as tierlm shows it"] = dict(messages=[{"role": "user", "content": "hi"},
    {"role": "assistant", "content": "<think>Greet back.</think>Hello!"}, {"role": "user", "content": "more"}],
    want_messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
                   {"role": "user", "content": "more"}])
EFFORTS = {"default": None, "low": "low", "high": "high", "max": "max"}

def for_template(msgs):          # (arguments as sent: the template writes text as it is; no null text; a developer
    return [{**m, "content": "" if m.get("content") is None else m["content"],      # message is a system one, as tierlm takes it)
             "role": "system" if m["role"] == "developer" else m["role"]} for m in msgs]

tpl = open(os.path.join(here, "mistral5-nemochonk.jinja"), encoding="utf-8").read()
jobs, wants = [], []
for cname, c in CASES.items():
    for ename, effort in EFFORTS.items():
        kw = {} if effort is None else {"reasoning_effort": effort}
        want = render_jinja_template(conversations=[for_template(c.get("want_messages", c["messages"]))], tools=c.get("tools"),
                                     chat_template=tpl, bos_token="<s>", eos_token="</s>", **kw)[0][0]
        jobs.append({"messages": c["messages"], "tools": c.get("tools", []), "effort": effort or "high"})
        wants.append((f"{cname} / {ename}", want))
r = subprocess.run([exe, "mistral5-prompt"], input=json.dumps(jobs).encode(), capture_output=True)
if r.returncode: sys.exit(f"tierlm-chat-check failed: {r.stderr.decode()[-500:]}")
got = r.stdout.decode("utf-8").split("\x01")[:-1]
assert len(got) == len(wants)
fails = []
for (label, want), g in zip(wants, got):
    if g != want:
        fails.append(label)
        if len(fails) <= 3:
            i = next((k for k in range(min(len(g), len(want))) if g[k] != want[k]), min(len(g), len(want)))
            print(f"DIFFERENT: {label}\n  template: ...{want[max(0, i - 60):i + 60]!r}\n  tierlm:   ...{g[max(0, i - 60):i + 60]!r}")

# How replies are shown, as they grow (every prefix of each must show a prefix of the whole one's display)
REPLIES = {
 "[THINK]Let me think.[/THINK]The answer is 4.": "<think>Let me think.</think>The answer is 4.",
 "[THINK]Run ls.[/THINK][TOOL_CALLS]bash[ARGS]{\"command\": \"ls\"}":
     "<think>Run ls.</think>\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
 "Both.[TOOL_CALLS]bash[ARGS]{\"command\": \"ls\"}[TOOL_CALLS]read[ARGS]{\"path\": \"a b\"}":
     "Both.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a b\"}}\n</tool_call>",
}
r = subprocess.run([exe, "mistral5-display"], input=json.dumps(list(REPLIES)).encode(), capture_output=True)
shown = r.stdout.decode("utf-8").split("\x01")[:-1]
for (raw, want), g in zip(REPLIES.items(), shown):
    if g != want:
        fails.append(f"display of {raw!r}"); print(f"DIFFERENT display:\n  want {want!r}\n  got  {g!r}")
print(f"{len(wants)} prompts and {len(REPLIES)} replies checked, {len(fails)} different")
print("PASS" if not fails else "FAIL: " + "; ".join(fails[:10]))
sys.exit(1 if fails else 0)
