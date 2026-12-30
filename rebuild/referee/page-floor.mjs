// page-floor.mjs SET...: the floor test in the real chat page (the preview's program and page, port 8041, its own settings and chats here).
//   SET: on (the preview's start file as it is) or off (without the six reply switches and the expert map: from the build where they are the default, =0)
//   or plain (this repo's own build and page, no switch set at all;
//   ZIP=folder: an unpacked zip's program and page instead). ONLY=castle,human: those prompts alone. Every reply runs to its end.
import { spawn } from "node:child_process"; import fs from "node:fs"; import os from "node:os"; import path from "node:path";
const T="C:/dev/referee/page-test", PV="C:/dev/tierlm-preview", U="http://127.0.0.1:8041", M="nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf";
const NEW=["GDN_ONE","PLAN_FAST","COMMIT_ASYNC","TAPS_ONE","ATTN_ONE","GROUP","PICKS"].map(x=>"TIERLM_Q4X_"+x);
const PR={castle:"please create for me a HIGHLY detailed, animated voxel scene of a castle with a moat and the surrounding land. Please make it a single HTML / three.js file.",
 human:"please create for me a class in c++ called human. I need it to have 23 properties to make it unique and I require it to have all the methods for the class. Please comment through out the class for all users to understand.",
 todo:"Write a complete Python command line todo app with argparse, a JSON file store, due dates, priorities, search and unit tests. Write out all the code in full.",
 snake:"Write a complete, polished snake game in a single HTML file with canvas, levels, obstacles, particles, sound effects made with WebAudio, a high score table and touch controls. Write out all the code in full.",
 inventory:"Write a complete inventory management REST API in Python with FastAPI and SQLite: products, suppliers, stock movements, users with roles, reports, validation, error handling and a full pytest suite. Write out all the code in full."};
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const bat=Object.fromEntries([...fs.readFileSync(PV+"/start-tierlm-preview.bat","utf8").matchAll(/^set "(TIERLM_\w+)=(.*?)"/gm)].map(m=>[m[1],m[2]]));
const base=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith("TIERLM_")));
const saved=JSON.parse(fs.readFileSync(T+"/tierlm-settings.json","utf8")).models[M];
let turn=+(process.env.TURN||0), all={on:[],off:[],plain:[]};
for(const set of process.argv.slice(2)){
  ++turn; const env={...base,...bat}; if(set==="off") for(const k of NEW) env[k]="0"; if(set==="plain") for(const k of Object.keys(bat)) delete env[k];
  const EXE=set==="plain"?(process.env.ZIP||"C:/dev/tierlm-rebuild/build-gate-cu12.9")+"/tierlm-server.exe":PV+"/tierlm-server.exe", WEB=set==="plain"?(process.env.ZIP||"C:/dev/tierlm-rebuild")+"/web":PV+"/web", LOG=`${T}/${turn}-${set}.log`, fd=fs.openSync(LOG,"w");
  const srv=spawn(EXE,["--web",WEB,"--host","127.0.0.1","--port","8041","--settings",T+"/tierlm-settings.json","--models","G:/Models","--detailed-log"],{cwd:T,env,stdio:["ignore",fd,fd]});
  let br,ws,prof;
  try{
    for(let i=0;i<100;++i){ try{ await fetch(U+"/api/info"); break; }catch{ await wait(300);} }
    const t0=Date.now(), r=await fetch(U+"/api/load",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model:M,...saved})}); const lt=await r.text();
    console.log(`== ${turn} ${set}: load ${r.status} in ${((Date.now()-t0)/1000).toFixed(0)} s ${r.ok?"":lt.slice(0,300)}`); if(!r.ok) continue;
    prof=fs.mkdtempSync(path.join(os.tmpdir(),"tierlm-page-"));
    br=spawn("C:/Program Files/BraveSoftware/Brave-Browser/Application/brave.exe",["--user-data-dir="+prof,"--remote-debugging-port=9333","--no-first-run","--no-default-browser-check","--window-size=1920,1080","--disable-backgrounding-occluded-windows","--disable-renderer-backgrounding",U],{stdio:"ignore"});
    for(let i=0;i<60;++i){ await wait(300); try{ const t=(await(await fetch("http://127.0.0.1:9333/json")).json()).find(x=>x.type==="page"&&x.url.startsWith(U)); if(t){ ws=new WebSocket(t.webSocketDebuggerUrl); break; } }catch{} }
    if(!ws) throw new Error("no page"); await new Promise(r=>ws.onopen=r);
    let id=0; const pend=new Map(); ws.onmessage=m=>{const d=JSON.parse(m.data),p=pend.get(d.id); if(p){pend.delete(d.id); d.error?p.no(new Error(d.error.message)):p.ok(d.result);}};
    const cdp=(method,params={})=>new Promise((ok,no)=>{pend.set(++id,{ok,no}); ws.send(JSON.stringify({id,method,params}));});
    const js=async e=>{const r=await cdp("Runtime.evaluate",{expression:e,awaitPromise:true,returnByValue:true}); if(r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0,400)); return r.result.value;};
    const shot=async n=>{const s=await cdp("Page.captureScreenshot",{format:"png"}); fs.writeFileSync(`${T}/${turn}-${set}-${n}.png`,Buffer.from(s.data,"base64"));};
    const replies=()=>fs.readFileSync(LOG,"utf8").match(/reply: \d+ tokens at .*/g)||[];
    await cdp("Runtime.enable"); await wait(4000);
    for(const [n,p] of Object.entries(PR)){ if(process.env.ONLY&&!process.env.ONLY.split(",").includes(n)) continue;
      await js(`$("newchat").click(); 1`); await wait(1200); const b=replies().length;
      await js(`$("input").value=${JSON.stringify(p)}; $("input").dispatchEvent(new Event("input",{bubbles:true})); $("send").click(); 1`);
      let k=0; while(replies().length===b && ++k<600) await wait(300);
      await wait(1800); const l=replies().at(-1)||"none", page=await js(`(document.body.innerText.match(/[^\\n]*tok\\/s[^\\n]*/g)||[]).slice(-4).join(" || ")`);
      const g=l.match(/reply: (\d+) tokens at ([\d.]+) tok\/s.*?([\d.]+) tokens per check/); if(g) all[set].push({n,turn,tok:+g[1],tps:+g[2],w:+g[3]});
      console.log(`${n.padEnd(10)} ${k>=600?"TIMED OUT ":""}${g?`${g[1]} tok, ${g[2]} tok/s, ${g[3]} words, ${(1000*g[3]/g[2]).toFixed(2)} ms a check`:l.slice(0,250)}\n   page: ${page.slice(0,500)}`);
      if(n==="castle"||n==="inventory") await shot(n);
      if(n==="inventory"){ await js(`document.querySelector('button[data-sec="model"]').click(); 1`); await wait(1500); await js(`$("map").scrollIntoView({block:"center"}); 1`); await wait(1500); console.log("expert map:",await js(`$("picks").textContent`)); await shot("map"); }
    }
    try{await cdp("Browser.close");}catch{} await wait(1500);
  } catch(e){ console.log("FAILED",e.message); } finally { try{br?.kill();}catch{} srv.kill(); await wait(2500); fs.closeSync(fd); if(prof) try{fs.rmSync(prof,{recursive:true,force:true});}catch{} }
}
for(const s of ["on","off","plain"]){const a=all[s]; if(!a.length) continue; const av=f=>a.reduce((x,y)=>x+f(y),0)/a.length; console.log(`${s}: ${a.length} replies, plain average ${av(x=>x.tps).toFixed(1)} tok/s, ${av(x=>x.w).toFixed(2)} words, ${av(x=>1000*x.w/x.tps).toFixed(2)} ms a check, shortest ${Math.min(...a.map(x=>x.tok))} tok`);}
process.exit(0);
