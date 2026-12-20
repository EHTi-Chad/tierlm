# Phase 9: making tierlm's page as smooth as Basalt's

Chad's note: Basalt's page feels "3D accelerated, fast and smooth". tierlm's feels a little notchy next to it. This phase measured why, then fixed what could be fixed safely in `web/index.html`. Nothing about the look or the features changed.

## How it was measured

- `rebuild/web/tools/fake_server.py` stands in for tierlm. It serves `web/` and streams a made-up Y1-style reply in tierlm's exact `/api/chat` format: Server-Sent Events, one `token` event per token with all 40 layers × 8 experts picked (Qwen4-35B-A3B's shape, 256 experts), keys sorted as nlohmann writes them, and events that pile up sent in one write as `AsyncSink` does. The reply has some prose, then a 1,500-line commented C++ class in one code block, then a list and a table. Rates tested: 50, 200, 500 and 1000 tok/s, with 16,000-token replies (2,000 at 50 tok/s).
- `measure.py` runs headless Chrome 158 (Playwright) with Model info open and the expert map on screen, sends the message and records:
  - every screen frame
  - long animation frames (LoAF), with the script that ran in them
  - layout and style counts and times (CDP, thread time)
  - two 2.5–4 s Chrome traces (early and late in the reply), giving main-thread CPU per frame
  - JS heap
  - scrolling the finished reply with the mouse wheel
- `trace.py` gives CPU per function call. `live_check.py` checks that the text drawn while streaming matches the reply drawn whole. `compare.py` prints the table below.
- Results are in `rebuild/web/results/before.json` (page at 59d8171) and `after.json`.

**What these numbers can and can't tell you.** The test machine is a 2-vCPU 2.3 GHz Xeon with no GPU. Chrome composites in software there, and other jobs kept the load average around 7. So **frames per second here is mostly a measure of a starved, software-drawn VM**: the idle page manages 60 fps, but during a stream the main thread got only part of a core. The reliable numbers don't depend on how busy the machine is: **main-thread CPU per second, CPU per frame, and CPU per call**. A 9950X3D core is roughly 3× faster than one of these vCPUs, so divide the CPU numbers by about 3 for Chad's PC. That's an estimate; it wasn't measured on his PC.

## Before and after

| | 50 tok/s before | after | 200 before | after | 500 before | after | 1000 before | after |
|---|---|---|---|---|---|---|---|---|
| Main-thread CPU, whole stream (ms per s) | 73 | 58 | 108 | 67 | 130 | 69 | 142 | 67 |
| CPU per frame, p95, late in the reply (ms) | 33.2 | 13.4 | 30.5 | 14.3 | 46.0 (early) | 20.3 | – | 19.0 |
| Layout time (ms per s) | 7.3 | 8.6 | 20.7 | 10.0 | 15.7 | 8.7 | 12.3 | 7.6 |
| Longest frame (ms) | 477 | 412 | 826 | 513 | 1530 | 510 | 1438 | 450 |
| Gap between frames, p95 (ms) | 400 | 233 | 467 | 283 | 933 | 300 | 1117 | 283 |
| Frames per second (starved VM) | 7.8 | 12.0 | 3.9 | 6.1 | 2.0 | 8.4 | 2.1 | 12.4 |
| Scrolling the finished reply, p95 (ms) | 33 | 17 | 67 | 50 | 50 | 33 | 33 | 33 |

The "before" page could not keep up at 500 and 1000 tok/s, so its late trace windows never happened ("–").

CPU per call (Chrome trace, thread time, 500 tok/s, this VM):

| | before | after |
|---|---|---|
| Expert map and speed graph, one drawing | 9.7 ms | 2.3 ms |
| The reply's once-a-frame update (text, live line, scroll) | 5.3 ms | 1.6 ms |
| Frames drawn in the same 3 s | 7 | 18 |

## The worst offenders found (before)

1. **The expert map.** 40 × 256 = 10,240 cells drawn one by one, each with its own colour lookup. Each lookup called `css()` and `performance.now()`. On top of that, 40 rows were sorted with a JavaScript comparison function. That took 9.7 ms per drawing here, about 15 ms on a fast PC according to the 0.9.12 notes. The page's own rule then waits 5× the drawing time before the next drawing (`max(33, 5 × cost)`). **So on Qwen4 the map, and the speed graph drawn with it, moved at about 13 frames a second on Chad's PC.** That is the "notchy" part you can see.
2. **The code block being written.** The C++ class has no blank line outside the fence, so up to 0.9.13 the whole block so far was made into HTML again and laid out every frame. At the end of the reply that was 50,000 characters, 60 times a second, getting slower as the block grew. Layout time grew from 7 to 21 ms/s at 200 tok/s.
3. **Meters set once per token.** The speed, context bar, context tooltip and peaks were all set on every token. Each `toLocaleString()` built a new number formatter, and each change marked the page for layout again. At 1000 tok/s that was 16 rounds of work per frame for one visible result.
4. **Speed graph.** Up to 6,000 dots were drawn again on every drawing.
5. **Extra layout per frame.** The map asked `getClientRects()` every frame to check it was visible, which forced a layout before the reply was updated. The reply's scroll check then forced a second one.
6. **The hit-rate meter.** 10 times a second, it sorted 40 rows of 256 with a comparison function.

Memory over a 16K reply stayed small in both versions: the JS heap went from about 7 MB to 9–19 MB, depending on when the garbage collector last ran. There was no leak.

## What changed (web/index.html only)

- **Expert map as one picture.** Each cell is one pixel in a small E×L image. The browser stretches that image over the canvas without smoothing: one draw call instead of up to 20,000. The gaps between experts, and the faint seams the one-by-one drawing had where an edge fell inside a pixel, are cut from a mask made once per size. Side-by-side screenshots of the old and new map differ by 1–3/255 on average, so the look is kept. Rings, the VRAM strip, Sorted / By id and Heat / Live are unchanged.
- **Rows sorted with the browser's own number sort.** Each expert's count and number are packed into one number, so ties keep the lower expert number first, as before. If counts aren't whole numbers, the old comparison sort is used.
- **The map runs at the screen's rate while tokens arrive.** The minimum gap is now 15 ms instead of 33 ms. The rule that the map never takes more than a fifth of the page's time is kept. Now that a drawing costs well under a millisecond on a fast PC, that means about 60 fps instead of about 13.
- **Visibility without forced layout.** An IntersectionObserver says when the map or graph is on screen. Nothing is drawn while it's scrolled away or closed.
- **Code blocks streamed as text.** While a fence is open, the block is built once. Each frame's new code is appended as text, in 64-line pieces that are blocks of their own (`.livecode`, which looks the same), so only the piece being written is laid out. The text before the fence is drawn once. When the fence closes, or anything looks unexpected, the old path takes over. The whole reply is still drawn once more at the end, as before. `live_check.py` shows identical text and code at every step, compared with the old page, on code, a web page (the Preview button still appears), thinking, lists, tables, maths and CRLF replies.
- **Meters once a frame.** The newest speed, context and peak are queued and written once per frame (`flushMeters`). The context meter does nothing when its value hasn't changed. Numbers go through one shared `Intl.NumberFormat`, which gives the same output as `toLocaleString()`. The live line under the reply is only rewritten when its text changes.
- **Speed graph dots kept in their own picture.** Only new dots are drawn. The picture is redrawn when the scale or colour changes, or when old dots drop off (at most 4 times a second).
- **Hit-rate meter** uses the native typed-array sort.

Not changed: the server, the wire format, the page's look, the reply's final rendering, and anything outside `web/index.html`. The `.livecode` rule is one line of CSS. Colours are read through a hidden element (`cssRgb`), so any CSS colour syntax works for the map.

## How Basalt stays smooth (ideas only, in my words)

- **The dashboard isn't driven by tokens.** Basalt's console gets one state snapshot a second. Between snapshots it animates on its own, with time-based easing: heat rises quickly and cools slowly, and sparks appear at each cell's measured rate. The motion is continuous whatever the token rate, so nothing jumps per token. *Fits tierlm:* yes. Meters now update once a frame, and the map's flash fade was already time-based. Next step: ease the numbers too (below).
- **Static parts drawn once, live parts on one canvas.** Its expert cells are built once per size; a canvas over them draws only what's alive, capped at about 45 fps and paused in a hidden tab. *Fits:* done in spirit, with the one-picture map, the gap mask made once, and the speed graph's picture of dots.
- **The chat redraws at most once per frame** (it cancels any pending frame and schedules one), replaces only the parts whose markup changed, and decides whether to follow the bottom before changing the page. tierlm already batched per frame (0.9.13). It now also skips unchanged parts in the live line and meters, and appends code instead of replacing it.
- **Motion through properties the GPU can handle alone.** Drawers slide with `transform`, toasts fade with opacity and transform, header bars use `backdrop-filter` blur, and meters glide with 0.6 s width transitions. It honours `prefers-reduced-motion`. That's much of the "3D accelerated" feel. tierlm's bars already have 0.25 s transitions. Moving panel slides to `transform` would be a look change, so it's left for Chad to decide.
- **Nothing runs while hidden.** Views start and stop their own timers. tierlm's map uses `requestAnimationFrame`, which the browser already pauses in a hidden tab, and it now stops while scrolled away too.

## What's left

1. **Token events are the biggest script cost now.** At 1000 tok/s, parsing 1,000 JSON events a second, each with 320 expert numbers, leads the profile (`streamReply`, `onToken`). A server change in `tools/server.cpp` would remove most of that: `AsyncSink` would merge the tokens that pile up into one event per write (text joined, picks summed). It's out of scope for a page-only phase, and it needs the page to read a "tokens" batch event.
2. **Eased scroll-follow.** New lines still push the reply up one line at a time, which looks steppy at 50 tok/s. A glide toward the bottom that stops when the reader scrolls up would feel more like Basalt. It wasn't done because it interacts with "scroll up to read while it writes" and with the other places that scroll to the bottom. It needs a careful design and a test.
3. **Eased numbers.** Show the speed as a smoothed rate (the last 1–2 s), changed smoothly, instead of the server's per-token value.
4. `content-visibility: auto` for old messages in long chats, so off-screen messages aren't laid out. Left out because it can make the scrollbar jump when a long saved chat opens.
5. True frame rates on a GPU machine weren't measured. This VM can't produce them.

## Wave 7 (w7-app): merged token events, eased scroll and speed

- **One event per write** (`tools/server.cpp`, `AsyncSink::merge` + `TokenBatch`). The page now asks `/api/chat` for
  `"merge_tokens": true`; the server then sends one `tokens` event per write (at most one write per 8 ms) with each
  token's text, position and time offset (`ago`), and every pick packed as base64 of 16-bit numbers instead of 320
  JSON numbers a token. Clients that don't ask get exactly the old stream: checked with a tiny MoE model (CPU build,
  temperature 0), old and new binaries give identical `/api/chat`, `/v1/chat/completions` (streamed and not),
  `/api/info`, `/api/models` and `/api/load` output apart from timing numbers. Merged, the same 300 tokens came as
  10 events instead of 302 with identical texts, positions and picks; `/v1/chat/completions` with `merge_tokens`
  gave 16 chunks instead of 302 with the same text.
- Measured with the new page against `fake_server.py` (now speaks the merged format; `--no-merge` keeps one event per
  token; merged writes every 8 ms as the server does), 8,000 tokens, Chrome CPU profile on this VM:

  | | 500 tok/s per token | merged | 1000 tok/s per token | merged |
  |---|---|---|---|---|
  | reading events (`streamReply`, ms) | 687 | 188 | 607 | 191 |
  | events + map counts (`streamReply` + `onToken` + decode, ms) | 1,068 | 731 | 1,005 | 785 |
  | garbage collection (ms) | 877 | 690 | 596 | 250 |

  Reading the stream costs about a third of what it did. The whole page's CPU per second didn't move outside this
  VM's noise (load average ~9), so the true gain on Chad's PC is still to be felt.
- **Eased scroll-follow** (`followBottom`): the reply glides to the newest line (80 ms time constant) instead of
  jumping a line at a time; same 400 px rule for when it follows; wheel up, touch or Up/PageUp/Home lets go until the
  reader is back at the bottom. Reduced motion: jumps as before.
- **Eased speed number** (`easeTps`): the tok/s number glides to the newest speed (~0.3 s) and lands exactly on the
  reply's own speed at the end. Look unchanged.
- Check on the page: `measure.py` as above; the counts on the expert map, tokens, speed-graph points and final text
  were identical merged and per token (3,000-token reply).

## How Chad can feel the difference

Same reply, same speed, side by side, with no model needed. From the repo, in two terminals:

```
git show 59d8171:web/index.html > old-index.html
python rebuild/web/tools/fake_server.py --port 8898 --tps 500 --page old-index.html
```
```
python rebuild/web/tools/fake_server.py --port 8899 --tps 500
```

1. Open http://127.0.0.1:8898/ (old) and http://127.0.0.1:8899/ (new) in two windows side by side.
2. In each, open **Model info** so the expert map shows.
3. Click **Send** in both. Making the reply takes the fake server about 5 s before it starts.

Watch the expert map: about 13 fps before, smooth after. Watch the code block late in the reply, and the speed graph. Try `--tps 1000`, or `--tokens 4000` for a quicker run.

With a real model: tierlm reads `web/index.html` from disk on every page load. Run a build with this branch's `web/`, or start tierlm with `--web <folder holding the new index.html>`, and compare against the current release's page on the same model.
