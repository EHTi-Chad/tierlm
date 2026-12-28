"""Saves a Claude Code session as readable text in .claude/transcripts/ (never committed: see .gitignore).

As a SessionEnd or PreCompact hook: reads the hook's JSON from stdin and uses its transcript_path. Prints nothing (what a
PreCompact hook prints becomes instructions for the summary) and never fails the session: problems go to errors.log there.
By hand, or from /handoff:  python .claude/hooks/save_transcript.py --this-session   saves the running session, prints the path.

The file is named after the time the session STARTED (2026-12-22_13-27_b032a6ef.txt), so each save of a session replaces its
earlier one, and /handoff knows the name before the session ends.
"""
import datetime, glob, json, os, sys, time, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, ".claude", "transcripts")


def when(ts):
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone()


def text_of(content):
    """The text of a message's or a tool result's content; pictures and files are only named."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for b in content if isinstance(content, list) else [content]:
        if not isinstance(b, dict):
            out.append(str(b))
        elif b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") in ("image", "document"):
            out.append("[%s left out]" % b["type"])
        elif b.get("type") == "tool_reference":
            out.append("[tool %s]" % b.get("tool_name", ""))
    return "\n".join(out)


def person(j, text):
    auto = j.get("isMeta") or text.lstrip().startswith(("<task-notification>", "[SYSTEM NOTIFICATION", "<system-reminder>", "<local-command"))
    return "CLAUDE CODE" if auto else "CHAD"


def blocks(j):
    """(who, text) for each readable part of one transcript line."""
    kind, content = j.get("type"), (j.get("message") or {}).get("content")
    if kind == "user":
        if j.get("isCompactSummary"):
            yield "SUMMARY AFTER COMPACTING", text_of(content)
        elif isinstance(content, str):
            yield person(j, content), content
        else:
            for b in content or []:
                if b.get("type") == "tool_result":
                    yield "TOOL FAILED" if b.get("is_error") else "TOOL RESULT", text_of(b.get("content"))
                else:
                    yield person(j, text_of([b])), text_of([b])
    elif kind == "assistant":
        for b in content or []:
            if b.get("type") == "text":
                yield "CLAUDE", b.get("text", "")
            elif b.get("type") == "tool_use":
                a = b.get("input") or {}
                yield "TOOL %s" % b.get("name", "?"), "\n".join(
                    "%s: %s" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in a.items())
    elif kind == "attachment":
        a = j.get("attachment") or {}
        if a.get("type") == "queued_command":
            human = (a.get("origin") or {}).get("kind") == "human"
            yield "CHAD, while Claude worked" if human else "CLAUDE CODE", text_of(a.get("prompt"))
        elif a.get("type") == "file":
            yield "FILE ATTACHED", str(a.get("filename"))


def save(path):
    parts, first, last, bad = [], None, None, 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                j = json.loads(line)
            except ValueError:                      # (a line still being written)
                bad += 1
                continue
            ts = j.get("timestamp")
            if ts:
                first, last = first or ts, ts
            for who, text in blocks(j):
                if text and text.strip():
                    parts.append("=== %s  %s\n%s\n" % (when(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "", who, text.strip()))
    if not parts:
        return None                                 # (a session nothing was said in)
    sid = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "%s_%s.txt" % (when(first).strftime("%Y-%m-%d_%H-%M"), sid[:8]))
    head = ("tierlm session %s\nstarted %s, saved up to %s\nArchive: don't read it in full, search it. PRIVATE: never commit it.\n"
            "The original: %s\n" % (sid, when(first).strftime("%Y-%m-%d %H:%M"), when(last).strftime("%Y-%m-%d %H:%M"), path))
    if bad:
        head += "%d lines couldn't be read\n" % bad
    tmp = "%s.%d.tmp" % (out, os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + "\n" + "\n".join(parts))
    os.replace(tmp, out)
    return out


def main():
    if "--this-session" in sys.argv:
        sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
        found = glob.glob(os.path.join(os.path.expanduser("~"), ".claude", "projects", "*", sid + ".jsonl")) if sid else []
        if not found:
            sys.exit("save_transcript: no transcript found for this session (CLAUDE_CODE_SESSION_ID is '%s')" % sid)
        out = save(max(found, key=os.path.getmtime))
        print(os.path.relpath(out, ROOT).replace("\\", "/") if out else "nothing to save yet")
        return
    event = "?"
    try:
        hook = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        event = hook.get("hook_event_name", "?")
        for _ in range(10):                         # (Claude Code writes the transcript a little behind: wait up to 2 s for it)
            if os.path.exists(hook["transcript_path"]):
                break
            time.sleep(0.2)
        save(hook["transcript_path"])
    except Exception:
        try:
            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, "errors.log"), "a", encoding="utf-8") as f:
                f.write("%s %s\n%s\n" % (datetime.datetime.now().isoformat(timespec="seconds"), event, traceback.format_exc()))
        except OSError:
            pass


main()
