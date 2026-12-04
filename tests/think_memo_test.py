"""The model's thinking, kept for apps that send its replies back without it (tools/think_memo.h).

Plays conversations the way an app runs them against tierlm-server: each request, then the reply as the model wrote
it (Qwen4's format: <think>reasoning</think>answer and tool calls). The next request has the earlier replies without
their thinking, as most apps send them, and the prompt tierlm builds for it must be the one it builds when the app
does send the thinking back ("reasoning_content"): what the model wrote, character for character. Also what must
not be put back: thinking for a reply the app changed, or one that another reply's thinking would fit by its text
alone.

usage: python tests/think_memo_test.py build/tierlm-chat-check
"""
import json, subprocess, sys

exe = sys.argv[1] if len(sys.argv) > 1 else "build/tierlm-chat-check"

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Execute a bash command", "parameters": {"type": "object", "properties": {
              "command": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["command"]}}},
         {"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {
              "path": {"type": "string"}}, "required": ["path"]}}}]
def tc(name, args):                      # a tool call as Qwen4 writes it
    return "<tool_call>\n<function=" + name + ">\n" + "".join(
        "<parameter=" + k + ">\n" + (v if isinstance(v, str) else json.dumps(v)) + "\n</parameter>\n" for k, v in args.items()) + "</function>\n</tool_call>"
def call(name, args, id, dumps=json.dumps):   # the same call as an app sends it back
    return {"id": id, "type": "function", "function": {"name": name, "arguments": dumps(args)}}

SYS = {"role": "system", "content": "You are a coding assistant."}
U1 = {"role": "user", "content": "list the files"}
U2 = {"role": "user", "content": "and now?"}
R1, R2, R3 = "I should run ls.\nThen report.", "Only one file: a.txt.", "The user asks again. Run ls once more."
LS = {"command": "ls -la", "timeout": 5}
T1 = {"role": "tool", "tool_call_id": "c1", "content": "a.txt\n"}

# Each case: the turns played (request, raw reply), the next request as the app sends it, and that request with the
# thinking as an app that keeps it would send it (None: nothing may be put back, the prompt is the request's own).
CASES = {}
def case(name, turns, messages, expect, tools=None, put_back=None):
    CASES[name] = dict(turns=turns, messages=messages, expect=expect, tools=tools or [], put_back=put_back)

case("a chat, two turns",
     [dict(messages=[U1], raw="<think>" + R1 + "</think>There is a.txt.")],
     [U1, {"role": "assistant", "content": "There is a.txt."}, U2],
     [U1, {"role": "assistant", "content": "There is a.txt.", "reasoning_content": R1}, U2], put_back=1)

loop1 = [SYS, U1]
loop2 = loop1 + [{"role": "assistant", "content": None, "tool_calls": [call("bash", LS, "c1")]}, T1]
loop3 = loop2 + [{"role": "assistant", "content": "There is a.txt."}, U2]
loop4 = loop3 + [{"role": "assistant", "content": "Again:", "tool_calls": [call("bash", {"command": "ls"}, "c2"), call("read", {"path": "a.txt"}, "c3")]},
                 {"role": "tool", "tool_call_id": "c2", "content": "a.txt"}, {"role": "tool", "tool_call_id": "c3", "content": "hello"}]
loop_turns = [dict(messages=loop1, raw="<think>" + R1 + "</think>\n\n" + tc("bash", LS)),
              dict(messages=loop2, raw="<think>" + R2 + "</think>There is a.txt."),
              dict(messages=loop3, raw="<think>" + R3 + "</think>Again:\n\n" + tc("bash", {"command": "ls"}) + "\n" + tc("read", {"path": "a.txt"}))]
def with_thinking(msgs, rs):
    out, rs = [], list(rs)
    for m in msgs:
        m = dict(m)
        if m["role"] == "assistant":
            r = rs.pop(0)
            if r: m["reasoning_content"] = r
        out.append(m)
    return out
case("a tool loop, each step", loop_turns, loop4, with_thinking(loop4, [R1, R2, R3]), TOOLS, put_back=3)

# the app trims the text, writes "" for no text, and rewrites the arguments (other key order, other spacing)
messy = [SYS, U1, {"role": "assistant", "content": "", "tool_calls": [call("bash", {"timeout": 5, "command": "ls -la"}, "x9", lambda a: json.dumps(a, indent=2))]},
         T1, {"role": "assistant", "content": "  There is a.txt.\n"}, U2]
case("text trimmed, arguments rewritten", loop_turns[:2], messy, with_thinking(messy, [R1, R2]), TOOLS, put_back=2)

# the app sends one reply's thinking itself: that one is the app's, the other is put back
own = [SYS, U1, {"role": "assistant", "content": None, "reasoning_content": "The app's own copy.", "tool_calls": [call("bash", LS, "c1")]}, T1,
       {"role": "assistant", "content": "There is a.txt."}, U2]
case("thinking the app sent is left alone", loop_turns[:2], own, with_thinking(own, [None, R2]), TOOLS, put_back=1)

# a reply the app changed (its text, or a call's arguments) is not the reply the thinking was for
case("an answer the app changed",
     [dict(messages=[U1], raw="<think>" + R1 + "</think>There is a.txt.")],
     [U1, {"role": "assistant", "content": "There is a.txt and b.txt."}, U2], None, put_back=0)
changed = [SYS, U1, {"role": "assistant", "content": None, "tool_calls": [call("bash", {"command": "ls", "timeout": 5}, "c1")]}, T1]
case("a call the app changed", loop_turns[:1], changed, None, TOOLS, put_back=0)

# the same answer after two different questions: each gets its own thinking, not the latest
same = [U1, {"role": "assistant", "content": "Done."}, U2, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "thanks"}]
case("the same answer twice",
     [dict(messages=[U1], raw="<think>first</think>Done."),
      dict(messages=[U1, {"role": "assistant", "content": "Done."}, U2], raw="<think>second</think>Done.")],
     same, with_thinking(same, ["first", "second"]), put_back=2)
# ... and the same answer after a question it wasn't given to: not put back
case("the same answer after another question",
     [dict(messages=[U1], raw="<think>first</think>Done.")],
     [U2, {"role": "assistant", "content": "Done."}, U1], None, put_back=0)

# a reply cut off while still thinking has no answer to be recognised by
case("cut off while thinking",
     [dict(messages=[U1], raw="<think>" + R1)],
     [U1, {"role": "assistant", "content": ""}, U2], None, put_back=0)
# a reply without thinking (thinking off)
case("no thinking",
     [dict(messages=[U1], raw="<think></think>There is a.txt.")],
     [U1, {"role": "assistant", "content": "There is a.txt."}, U2], None, put_back=0)

def run(mode, items):
    return subprocess.run([exe, mode], input=json.dumps(items).encode(), stdout=subprocess.PIPE, check=True).stdout.decode("utf-8")

names = list(CASES)
got = [json.loads(l) for l in run("kept-thinking", [dict(turns=CASES[n]["turns"], tools=CASES[n]["tools"], messages=CASES[n]["messages"]) for n in names]).splitlines()]
ref = run("qwen4-prompt", [dict(messages=CASES[n]["expect"] or CASES[n]["messages"], tools=CASES[n]["tools"], effort="high") for n in names]).split("\x01")
bad = 0
for n, g, r in zip(names, got, ref):
    c = CASES[n]
    ok = g["prompt"] == r and g["put_back"] == c["put_back"]
    if c["expect"] is not None:                                     # (and the thinking really is in there)
        ok = ok and all(m["reasoning_content"] in g["prompt"] for m in c["expect"] if m.get("reasoning_content"))
    print(("ok   " if ok else "FAIL ") + n + f": {g['put_back']} put back")
    if not ok:
        bad += 1
        print("  got:      " + json.dumps(g["prompt"]))
        print("  expected: " + json.dumps(r))
print(f"{len(names)} conversations, {bad} wrong, " + ("PASS" if not bad else "FAIL"))
sys.exit(1 if bad else 0)
