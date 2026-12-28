"""SessionStart hook (new session, /clear): puts STATUS.md in Claude's context, then Chad's instruction for the start.

Claude Code shows Claude only the first 2,000 characters of a hook's output that is over 10,000. STATUS.md may grow past that,
so .claude/settings.json runs this once for each part:  print_status.py 1, 2 and 3. A part with nothing in it prints nothing.
When it is longer than three parts, the third is its last section, the exact next step.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIMIT, PARTS = 9000, 3
SAY = ("Tell Chad in three lines where things stand. On the 5090 PC, then wait for his go before using the graphics card. "
       "On the 5080 PC he gave it on Dec 28, 2026: go on with the exact next step.")
LAST = "## Exact next step"


def split(text):
    parts = [""]
    for line in text.splitlines(keepends=True):
        if parts[-1] and len(parts[-1]) + len(line) > LIMIT:
            parts.append("")
        parts[-1] += line
    return parts


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    try:
        with open(os.path.join(ROOT, "STATUS.md"), encoding="utf-8") as f:
            text = f.read()
        parts = split(text)
    except OSError as e:
        parts = ["STATUS.md could not be read (%s): tell Chad.\n" % e]
    if len(parts) > PARTS:                          # (far over the 150 lines /handoff keeps to)
        end = text[text.rfind(LAST):] if LAST in text else ""       # the last part is always the next step, never cut off
        parts = parts[:PARTS - 1] + ["[STATUS.md is longer than this: read the middle from the file. Its last section:]\n\n" + end[:LIMIT]]
    if n > len(parts):
        return
    print("STATUS.md of tierlm, part %d of %d, printed by Chad's own session-start hook (.claude/settings.json):\n" % (n, len(parts)))
    print(parts[n - 1])
    if n == len(parts):
        print("Chad's instruction for the start of every session: " + SAY)


main()
