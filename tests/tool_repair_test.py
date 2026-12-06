"""Tool calls small models write almost right are read anyway (0.9.9), and one that can't be read says why.

usage: python tests/tool_repair_test.py build/tierlm-chat-check

With TIERLM_TOOL_REPAIR=0 in the environment, the repaired cases must come out as before (no call)."""
import json, os, subprocess, sys

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {
             "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}}}}]
RF = {"name": "read_file", "arguments": {"path": "a.txt"}}

def tc(body): return "Let me look.\n<tool_call>\n" + body + "\n</tool_call>"

# (reply, the call it must give or None, "bad" must be set)
CASES = {
    "well formed": (tc('{"name": "read_file", "arguments": {"path": "a.txt"}}'), RF, False),
    "trailing commas": (tc('{"name": "read_file", "arguments": {"path": "a.txt",},}'), RF, False),
    "closing braces left off": (tc('{"name": "read_file", "arguments": {"path": "a.txt"'), RF, False),
    "line breaks inside a string": (tc('{"name": "edit_file", "arguments": {"path": "a.py", "old_text": "x = 1\n", "new_text": "x = 2\n"}}'),
                                    {"name": "edit_file", "arguments": {"path": "a.py", "old_text": "x = 1\n", "new_text": "x = 2\n"}}, False),
    "code fence": (tc('```json\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```'), RF, False),
    "name in another case": (tc('{"name": "Read_File", "arguments": {"path": "a.txt"}}'), RF, False),
    "functions. prefix, arguments as a string": (tc('{"name": "functions.read_file", "arguments": "{\\"path\\": \\"a.txt\\",}"}'), RF, False),
    "Python literals": (tc('{"name": "read_file", "arguments": {"path": "a.txt", "all": True, "skip": None}}'),
                        {"name": "read_file", "arguments": {"path": "a.txt", "all": True, "skip": None}}, False),
    "brackets inside strings": (tc('{"name": "edit_file", "arguments": {"path": "a", "new_text": "if (x) { y(\\"]\\"); }"}}'),
                                {"name": "edit_file", "arguments": {"path": "a", "new_text": 'if (x) { y("]"); }'}}, False),
    "XML form, name in capitals": (tc("<function=READ_FILE>\n<parameter=path>\na.txt\n</parameter>\n</function>"), RF, False),
    "words, not a call": (tc("read the file please"), None, True),
    "unquoted keys": (tc("{name: read_file}"), None, True),
}

exe = sys.argv[1]
def run(env):
    r = subprocess.run([exe, "tool-reply"], input=json.dumps([{"raw": c[0], "tools": TOOLS} for c in CASES.values()]),
                       capture_output=True, text=True, env=env, encoding="utf-8")
    return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]

fail = 0
for (name, (raw, want, bad)), got in zip(CASES.items(), run(dict(os.environ))):
    calls = [{"name": c["name"], "arguments": c["arguments"]} for c in got["calls"]]
    ok = (calls == [want] if want else calls == []) and bool(got["bad"]) == bad and got["display"] == "Let me look."
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {got}"))
    fail += not ok
# switched off: the repaired cases give no call, as before
off = run(dict(os.environ, TIERLM_TOOL_REPAIR="0"))
for (name, (raw, want, bad)), got in zip(CASES.items(), off):
    if name in ("trailing commas", "closing braces left off", "line breaks inside a string", "code fence", "name in another case"):
        same = got["calls"] == [] or got["calls"][0]["name"] != "read_file" if name == "name in another case" else got["calls"] == []
        if not same: print(f"FAIL off: {name} still repaired: {got}"); fail += 1
print("PASS" if not fail else f"{fail} FAILED")
sys.exit(1 if fail else 0)
