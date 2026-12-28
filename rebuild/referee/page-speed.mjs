// page-speed.mjs MODE...: what the chat page costs a reply. Opens the real page (test server of nemochonk/nc.py, port 8043, model loaded) in an
// Edge window (BROWSER: another one) of its own with a temporary profile, sends a code prompt, stops it after SECS (12) seconds and prints the server's numbers.
//   MODE  api (no page; the window closed), page1, page2, page3 (Screen drawing: every, every 2nd, every 3rd frame), page20, page30, page60 (about
//         so many drawings a second, 0.9.14), hidden (page minimised), any with +WxH: a window of that many screen pixels (page30+3840x2160),
//         any with +max: the window as large as the screen; with +js: runs env JS in the page first
import { spawn } from "node:child_process"; import fs from "node:fs"; import os from "node:os"; import path from "node:path";
const LOG = (process.env.NC_WORK || "C:/dev/referee/qwen4-data/work-page") + "/server.log", SECS = +(process.env.SECS || 12), U = "http://127.0.0.1:8043";
const kept = l => { const k = l.match(/(\d+) of (\d+) guesses kept/), t = l.match(/reply: (\d+) tokens.*?([\d.]+) tokens per check/); return k && t ? `, ${(k[2] / (t[1] / t[2])).toFixed(1)} guesses a check, ${(100 * k[1] / k[2]).toFixed(0)}% kept` : ""; };
let P = process.env.PROMPT || "please create for me a HIGHLY detailed, animated voxel scene of a castle with a moat and the surrounding land. Please make it a single HTML / three.js file.";
const wait = ms => new Promise(r => setTimeout(r, ms)), prof = fs.mkdtempSync(path.join(os.tmpdir(), "tierlm-page-"));
const edge = [...(process.env.BROWSER ? [process.env.BROWSER] : []), "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe"].find(f => fs.existsSync(f));
let br, ws, id = 0; const pend = new Map();
const cdp = (method, params = {}) => new Promise((ok, no) => { pend.set(++id, { ok, no }); ws.send(JSON.stringify({ id, method, params })); });
const js = async e => { const r = await cdp("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 300)); return r.result.value; };
async function open() {
  br = spawn(edge, ["--user-data-dir=" + prof, "--remote-debugging-port=9333", "--no-first-run", "--no-default-browser-check", "--window-size=1920,1080", "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", "--disable-features=CalculateNativeWinOcclusion", ...(process.env.FLAGS || "").split(" ").filter(Boolean), "--app=" + U]);
  for (let i = 0; i < 40; ++i) { await wait(300); try { const t = (await (await fetch("http://127.0.0.1:9333/json")).json()).find(x => x.type === "page" && x.url.startsWith(U)); if (t) { ws = new WebSocket(t.webSocketDebuggerUrl); break; } } catch {} }
  await new Promise(r => ws.onopen = r);
  ws.onmessage = m => { const d = JSON.parse(m.data), p = pend.get(d.id); if (p) { pend.delete(d.id); d.error ? p.no(new Error(d.error.message)) : p.ok(d.result); } };
  await cdp("Runtime.enable"); await wait(3000);
}
async function close() { try { await cdp("Browser.close"); } catch {} ws = null; await wait(1500); }
const last = () => (fs.readFileSync(LOG, "utf8").match(/reply: \d+ tokens at .*/g) || []).at(-1) || "";
for (const arg of process.argv.slice(2)) {
  const [mode, pf] = arg.split("@");                                 // (mode@file: the prompt from that file)
  if (pf) P = fs.readFileSync(pf, "utf8");
  const before = last(); let extra = "";
  if (mode === "api") {
    if (ws) await close();
    const c = new AbortController(), t = setTimeout(() => c.abort(), SECS * 1000);
    try { const r = await fetch(U + "/api/chat", { method: "POST", signal: c.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ messages: [{ role: "user", content: P }], temperature: 1, top_p: .95, top_k: 20, min_p: .05, repeat_penalty: 1, presence_penalty: 0, max_tokens: 30000, workspace: false, merge_tokens: true }) }); for await (const _ of r.body); } catch {}
    clearTimeout(t);
  } else {
    if (!ws) await open();
    const k = +(mode.match(/page(\d+)/)?.[1] || 1);
    await js(`localStorage.setItem("tierlm.drawevery","${k}"); drawEvery=${k}; $("newchat").click(); 1`);
    if (mode.includes("+js")) await js(process.env.JS);
    const w = await cdp("Browser.getWindowForTarget").catch(() => null);
    if (w) await cdp("Browser.setWindowBounds", { windowId: w.windowId, bounds: { windowState: mode.startsWith("hidden") ? "minimized" : mode.includes("+max") ? "maximized" : "normal" } });
    const wh = mode.match(/\+(\d+)x(\d+)/);
    if (w && wh) { const d = await js("devicePixelRatio"); await cdp("Browser.setWindowBounds", { windowId: w.windowId, bounds: { left: 0, top: 0, width: Math.round(wh[1] / d), height: Math.round(wh[2] / d) } }); }
    await js(`if (!window.__lr) { window.__lr = liveReply; liveReply = (...a) => { ++window.__d; return window.__lr(...a); }; } window.__d = 0; 1`);
    await wait(500);
    await js(`$("input").value=${JSON.stringify(P)}; $("input").dispatchEvent(new Event("input",{bubbles:true})); window.__f=0; (function f(){ if(window.__f>=0){ ++window.__f; requestAnimationFrame(f);} })(); window.__t=performance.now(); $("send").click(); 1`);
    await wait(SECS * 1000);
    extra = await js(`(()=>{ const r=(window.__f/((performance.now()-window.__t)/1000)).toFixed(0)+" frames/s, "+(window.__d/((performance.now()-window.__t)/1000)).toFixed(0)+" drawings/s, "+document.visibilityState+", "+innerWidth*devicePixelRatio+" x "+innerHeight*devicePixelRatio; window.__f=-1e9; if (busy) $("stop").click(); return r; })()`);
  }
  for (let i = 0; i < 20 && last() === before; ++i) await wait(200);
  const l = last(), n = l.match(/reply: (\d+) tokens at ([\d.]+) tok\/s.*?([\d.]+) tokens per check.*guessing ([\d.]+) ms, checking ([\d.]+)/);
  console.log(arg.split("/").at(-1).padEnd(8), l === before ? "no reply logged" : n ? `${n[1]} tok, ${n[2]} tok/s, ${n[3]} words a check, ${(1000 * n[3] / n[2]).toFixed(2)} ms a check all in (guessing ${n[4]}, checking ${n[5]})${kept(l)}` : l.slice(0, 160), extra);
}
if (ws) await close();
await wait(500); try { fs.rmSync(prof, { recursive: true, force: true }); } catch {}
process.exit(0);
