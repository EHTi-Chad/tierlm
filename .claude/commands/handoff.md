---
description: Write the handoff: replace STATUS.md, update the model and untested lists, commit, do not push
---

Do a project handoff. Write only what you verified this session; mark anything else "unverified".

1. `git status` and `git log -5`. If anything is uncommitted or the build is broken, tell me first and stop.
2. **Replace `STATUS.md`.** Write it fresh from what is true now; don't edit the old one line by line and don't carry history
   forward. Keep these sections and nothing else: Released; The goal, and where we are; Current task; Next, in this order (five
   at most); Waiting on Chad; Known faults; Exact next step; the transcript line.
   - **Hard limits: 6,000 bytes, 70 lines, no line over 300 characters.** Check with `wc -c STATUS.md` and say the number. Over
     the limit: cut, don't squeeze. The oldest and the already-finished go first.
   - One current task. "Exact next step" is one short paragraph a new session can act on, and waits on nothing Chad has parked.
   - Numbers: only the goal table (Basalt, ours, floor), with his own test kept apart from Claude's. Every other number goes in
     the results folder.
   - Last line, from `python .claude/hooks/save_transcript.py --this-session`:
     `Last session transcript: <path> (archive, search it, don't read it)`
3. **Where the rest goes.** Each fact in one file, and none of it in `STATUS.md`:
   - Measurements, every run listed: a dated folder under `rebuild/results/`.
   - A model's state: `rebuild/MODELS.md`. Tick a box only when a result exists and name its folder; untick it if later work
     made the result stale. One note line a family: replace it, don't add another.
   - What wasn't tested: `rebuild/UNTESTED.md`. Take a line out when a result exists. A new gap replaces the older line about
     the same thing. It stays under 60 lines: what is true of most families goes in "Thin everywhere" once, not once a family.
   - A lesson: `rebuild/LESSONS.md`, only if it isn't there already in other words, under its topic, in one or two lines. Under
     140 lines: merge before adding.
   - A new rule from Chad: `CLAUDE.md`, as it stands now, without the date or what it replaced. Never cut a rule and never
     change SCOPE: only Chad does. A change in how we work: `PROCESS.md`.
   - What happened and what was tried: the commit message and the results folder. Nowhere else.
4. Commit as `ehti-chad <chad@ehti.ca>`, plain message, no session links. Do not push. Nothing from `.claude/transcripts/` is
   ever committed: the repo is public.
5. Tell me in five lines: what changed, the number that matters, what is waiting on me.
6. Is it a good time for a new session, and why: yes when a piece is finished and committed, no when something is half done or running.
7. Two lines of their own, each only when checked:
   - `Handoff is done` (the commit exists and `git status` is clean), with the commit and STATUS.md's size in bytes
   - `Push is done` (`git ls-remote` shows the same commit). If I haven't asked for a push: `Push is NOT done: you haven't asked for it`,
     and ask me. If either failed, say so and leave out the last line.
8. End with exactly this line: Type /clear to start the next session.
