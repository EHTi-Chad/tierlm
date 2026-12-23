---
description: Write the handoff: bring STATUS.md and rebuild/MODELS.md up to date, commit, do not push
---

Do a project handoff. Write only what you verified this session; mark anything else "unverified".

1. Run `git status` and `git log -5`. If anything is uncommitted or the build is broken, tell me first and stop.
2. Rewrite `STATUS.md` in the repo root, and no other status file anywhere. Keep its sections and keep it under 150 lines:
   - Top line: today's date and time (Toronto) and the commit it describes
   - State: branch, last commit, what is pushed, last build Chad tested, what is on GitHub, what Chad asked for, the parts table
   - Numbers: with model, context, KV type, sampling and hardware. Keep "Confirmed by Chad" separate from
     "Claude's measurements". List every run, slow ones included
   - In progress: what is done, what is left
   - Next, in this order
   - Tried and failed: what didn't work this session and why
   - Not tested: never drop this section. Take a line out only when a result exists, and add whatever this session left untested
   - Open questions for Chad
   - Exact next step: one paragraph a new session can act on. It must not wait on anything Chad has parked
   - The very last line, from the path that `python .claude/hooks/save_transcript.py --this-session` prints (the hooks keep that file
     up to date until the session ends):
     `Last session transcript: <path> (archive, do not read in full; search it only when STATUS.md lacks something)`
3. Bring `rebuild/MODELS.md` up to date for every model this session touched, both spill columns included. Tick a box only when there
   is a result to point to, and name the result in the notes. Untick it if later work made the result stale.
4. A new permanent rule or lesson goes in `CLAUDE.md`. A change to the plan or process goes in `HANDOFF.md`. Each fact lives in one
   file. `CLAUDE.md` stays under 150 lines: if it won't fit, move the lessons to `rebuild/LESSONS.md` and link to it. Never cut a rule,
   and never change the SCOPE block: only Chad does.
5. Put new measurements in a dated folder under `rebuild/results/`.
6. Commit as `ehti-chad <chad@ehti.ca>`, plain message, no session links. Do not push. Nothing from `.claude/transcripts/` is ever
   committed: the repo is public.
7. Give me a five-line summary: what changed, the number that matters, what is waiting on me.
8. Tell me whether it's a good time to start a new session, and why: yes when a piece is finished and committed, no when something
   is half done or still running.
9. Then the confirmation Chad asked for (Dec 23), so he knows he can use /clear. Two lines of their own, each only when it is checked:
   - `Handoff is done` (the commit exists and `git status` is clean), with the commit
   - `Push is done` (`git ls-remote` shows the same commit on GitHub). If he hasn't asked for a push: `Push is NOT done: you haven't asked for it`,
     and ask him. If one failed, say so instead, and leave out line 10.
10. End with exactly this line: Type /clear to start the next session.
