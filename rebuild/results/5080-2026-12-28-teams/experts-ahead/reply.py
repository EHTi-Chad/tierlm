# reply.py TAG VRAM_LIMIT_MB [ENV=V ...]: one start of the server (C:/dev/referee/ahead/bin, port 8049, its own folder with the same learned experts every
# start), Qwen4 NVFP4 at 128K, f16, no guessing, VRAM experts following, the card held to VRAM_LIMIT_MB (0: the whole card). Then, each in a new chat,
# temperature 0: a short warm-up; a 300-token reply after a long prompt (longq.txt, 4,906 tokens); three 300-token replies to a short code question
# (human.txt); a 300-token reply after a longer prompt (long2.txt, 16,840 tokens); three more code replies. Prints prompt and reply speeds, the
# log's memory lines and the card's free memory at the end; the texts go to C:/dev/referee/ahead/reply-TAG/. Uses the graphics card.
import sys, json, os, shutil, subprocess, time, urllib.request
tag, limit = sys.argv[1], int(sys.argv[2])
W = 'C:/dev/referee/ahead/reply-' + tag; U = 'http://127.0.0.1:8049'; Q = 'C:/dev/referee/qsa/'
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
if os.path.isdir(Q + 'srv/tierlm-usage'): shutil.copytree(Q + 'srv/tierlm-usage', W + '/tierlm-usage')
env = {k: v for k, v in os.environ.items() if not k.startswith('TIERLM_')}
env.update(x.split('=', 1) for x in sys.argv[3:])
def post(p, b): return urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=1800)
log = open(W + '/server.log', 'w')
p = subprocess.Popen(['C:/dev/referee/ahead/bin/tierlm-server.exe', '--web', 'C:/dev/tierlm-rebuild/web', '--host', '127.0.0.1', '--port', '8049', '--settings', W + '/settings.json',
                      '--models', 'C:/tierlm/models', '--detailed-log'], cwd=W, env=env, stdout=log, stderr=log, creationflags=0x08000000)
def chat(f, n, name):
    q = open(Q + f, encoding='utf-8').read(); txt = []; last = {}
    for l in post('/api/chat', {'messages': [{'role': 'user', 'content': q}], 'temperature': 0, 'max_tokens': n, 'think': False, 'workspace': False, 'commands': False, 'screenshots': False}):
        if not l.startswith(b'data: {'): continue
        j = json.loads(l[6:])
        if j.get('type') == 'done': last = j
        elif j.get('type') == 'error': print('   ERROR', str(j)[:300])
        elif 'texts' in j: txt += j['texts']
        elif j.get('type') == 'token': txt.append(j.get('text', ''))
    open('%s/%s.txt' % (W, name), 'w', encoding='utf-8').write(''.join(txt))
    ps = last.get('prompt_s', 0) or 0
    print('   %-8s prompt %5d tokens in %.3f s (%.0f tok/s); reply %d tokens at %.1f tok/s' % (name, last.get('n_prompt', 0), ps, last.get('n_prompt', 0) / ps if ps else 0, last.get('n_gen', 0), last.get('gen_tps', 0)), flush=True)
try:
    for _ in range(200):
        if p.poll() is not None: raise SystemExit('the server stopped')
        try: urllib.request.urlopen(U + '/api/info', timeout=2); break
        except Exception: time.sleep(.3)
    b = dict(model='nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf', device='CUDA0', ctx=131072, kv_type='f16', batch=0, speculative=False, dflash=False, lookup=0, split_mode='auto',
             hot_experts=True, live_experts=True, lend_vram=True, threads=8, thinking=False, vram_limit_mb=limit)
    t0 = time.time()
    try: r = post('/api/load', b).read().decode()
    except urllib.error.HTTPError as e: r = 'HTTP %d ' % e.code + e.read().decode()
    print('%s: loaded in %.0f s %s' % (tag, time.time() - t0, r[:120].replace('\n', ' ')), flush=True)
    chat('human.txt', 60, 'warm')
    chat('longq.txt', 300, 'long')
    for k in (1, 2, 3): chat('human.txt', 300, 'code%d' % k)
    chat('long2.txt', 300, 'longer')
    for k in (4, 5, 6): chat('human.txt', 300, 'code%d' % k)
    print('   card:', subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.free', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(), '(used, free, the server still loaded)')
finally:
    p.terminate(); p.wait(); log.close()
for l in open(W + '/server.log', errors='replace'):
    if 'page-lock' in l or 'RAM pool:' in l or 'ahead of' in l or 'engine memory' in l or 'tokens at once' in l or '16 tokens at a time' in l or 'VRAM lent' in l or 'not used' in l: print('   log:', l.strip()[:330])
