# needle.py NAME MODEL CTX [TOKENS,...]: known answers without the server (the dev server predates the kernel): a 5-digit code hidden in real text
# (this repo's notes, w/text.txt), asked for at the end in the model's own chat format; tierlm-logits reads it at once and writes 24 greedy tokens,
# with TIERLM_Q4X_PREFILL_I8=0 and =1. Two depths a length, a different code each. Takes the card lock for the whole run. GEN=n: tokens written.
import sys, os, subprocess, struct, time, random, shutil
N, M, C = sys.argv[1], sys.argv[2], sys.argv[3]; LENS = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '3000,10000,24000').split(',')]
W = 'C:/dev/referee/i8-families/w/'; B = 'C:/dev/referee/i8-families/bin/tierlm-logits.exe'; LOCK = 'C:/dev/referee/card.lock'; GEN = os.environ.get('GEN', '24')
def vocab(p):
    f = open(p, 'rb'); f.read(8); nt, nk = struct.unpack('<QQ', f.read(16))
    def s(): n = struct.unpack('<Q', f.read(8))[0]; return f.read(n)
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nk):
        k = s(); t = struct.unpack('<I', f.read(4))[0]
        if t == 8: s()
        elif t == 9:
            et, n = struct.unpack('<IQ', f.read(12))
            if et == 8:
                v = [s() for _ in range(n)]
                if k == b'tokenizer.ggml.tokens': return v
            else: f.seek(sz[et] * n, 1)
        else: f.read(sz[t])
V = vocab(M)
def text(ids): return b''.join(V[i] for i in ids if 0 <= i < len(V)).decode('utf8', 'replace').replace('\u0120', ' ').replace('\u2581', ' ').replace('\u010a', '\n')
FMT = {'llama': '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n',
       'qwen3': '<|im_start|>user\n%s /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
       'q38': '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'q36': '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
       'gemma3': '<bos><start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n', 'glm': '[gMASK]<sop><|user|>\n%s<|assistant|>\n<think></think>\n'}[N]
src = open(W + 'text.txt', encoding='utf8', errors='replace').read(); r = random.Random(11); cpt = len(src) / len(open(W + 'ids-%s.txt' % N).read().split())
while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: time.sleep(0.03)
open(LOCK + '/owner.txt', 'w').write('i8-families tester (part 5), %s known answers, %s\n' % (N, time.strftime('%H:%M')))
try:
    ok = {'0': 0, '1': 0}; n = 0
    for L in LENS:
        for depth in (0.25, 0.7):
            code = str(r.randrange(10000, 99999)); ch = int(L * cpt); a = src.rfind('\n', 0, int(ch * depth)) + 1; n += 1
            body = 'Read these notes.\n\n' + src[:a] + '\nRemember: the gate code is ' + code + '.\n\n' + src[a:ch] + '\n\nWhat is the gate code hidden in the notes? Answer with the number only.'
            pf = W + 'needle-%s.txt' % N; open(pf, 'w', encoding='utf8', newline='').write(FMT % body); out = []
            for s in '01':
                e = dict(os.environ, TIERLM_CTX=C, TIERLM_ENGINE='2', TIERLM_MTP='0', TIERLM_DFLASH='0', TIERLM_SPEC_OFF='1', TIERLM_TIMING='1', TIERLM_TEXT=pf, TIERLM_TEXT_SPECIAL='1', TIERLM_Q4X_PREFILL_I8=s,
                         TIERLM_VRAM_NOTE=W + 'note-%s.needle%s' % (N, s))
                if os.path.exists(W + 'note-%s.base' % N): shutil.copy(W + 'note-%s.base' % N, W + 'note-%s.needle%s' % (N, s))
                p = subprocess.run([B, M, '--gen', GEN, '1'], env=e, capture_output=True, text=True, errors='replace')
                open(W + '%s.needle%s.err' % (N, s), 'a').write(p.stderr)
                ids = [int(x) for x in p.stdout.split() if x.lstrip('-').isdigit()]; t = text(ids); got = code in t.replace(',', '').replace(' ', ''); ok[s] += got
                tk = [l for l in p.stderr.splitlines() if l.startswith('TIERLM_TEXT:') or l.startswith('time: prompt')]
                used = 'whole numbers' in p.stderr
                out.append('I8=%s%s %s %r' % (s, ' (kernel on)' if used else '', 'RIGHT' if got else 'WRONG', t[:60]))
            print('%s | code %s at %.0f%% | %s | %s' % ('; '.join(x.strip() for x in tk)[:90], code, depth * 100, out[0], out[1]), flush=True)
    print('%s: right off %d of %d, on %d of %d' % (N, ok['0'], n, ok['1'], n))
finally:
    shutil.rmtree(LOCK, ignore_errors=True)
