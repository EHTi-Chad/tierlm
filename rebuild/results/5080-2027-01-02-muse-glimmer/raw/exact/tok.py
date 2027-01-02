# tok.py MODEL.gguf TEXT.txt OUT.txt [MAXTOKENS]: token ids of a text by the file's own BPE words and merges, BOS first. For the reference's test text only:
# the split before the merges is a plain GPT-2-like one, NOT proven to be the model's `llama4` split.
import struct, sys, re
f = open(sys.argv[1], 'rb')
def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def s(): return f.read(rd('Q')).decode('utf-8', 'replace')
S = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return s()
    if t == 9: et, n = rd('I'), rd('Q'); return [val(et) for _ in range(n)]
    return rd(S[t])
assert f.read(4) == b'GGUF'; rd('I'); rd('Q'); nk = rd('Q'); K = {}
for _ in range(nk): k = s(); K[k] = val(rd('I'))
toks = K['tokenizer.ggml.tokens']; ids = {t: i for i, t in enumerate(toks)}; rank = {tuple(m.split(' ', 1)): i for i, m in enumerate(K['tokenizer.ggml.merges'])}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
enc = {b: chr(c) for b, c in zip(bs, cs)}
def bpe(w):
    p = [enc[b] for b in w.encode('utf-8')]
    while len(p) > 1:
        best = min(((rank.get((p[i], p[i + 1]), 1 << 60), i) for i in range(len(p) - 1)))
        if best[0] == 1 << 60: break
        a, b = p[best[1]], p[best[1] + 1]; q = []; i = 0
        while i < len(p):
            if i + 1 < len(p) and p[i] == a and p[i + 1] == b: q.append(a + b); i += 2
            else: q.append(p[i]); i += 1
        p = q
    return p
text = open(sys.argv[2], encoding='utf-8').read(); out = [K['tokenizer.ggml.bos_token_id']]; miss = 0
for w in re.findall(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+|_", text):
    for t in bpe(w):
        if t in ids: out.append(ids[t])
        else: miss += 1
mx = int(sys.argv[4]) if len(sys.argv) > 4 else len(out); out = out[:mx]
open(sys.argv[3], 'w').write(' '.join(map(str, out))); print(len(out), 'tokens,', miss, 'pieces not in the vocabulary')
print(repr(''.join(toks[i] for i in out[1:40])))
