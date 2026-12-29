# extract.py MODEL.gguf OUTDIR PREFIX NAME...  : (no NAME: lists the file's tensors) writes each named tensor's raw bytes (as in the file) to OUTDIR/PREFIX.NAME.bin and a line "name type dims bytes" to OUTDIR/PREFIX.index.txt
import struct, sys, os
f = open(sys.argv[1], 'rb'); out, pre, want = sys.argv[2], sys.argv[3], sys.argv[4:]
def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def s(): return f.read(rd('Q')).decode('utf-8', 'replace')
F = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    if t == 8: return s()
    if t == 9:
        et, n = rd('I'), rd('Q')
        if et in F: sz = struct.calcsize(F[et]); f.seek(n * sz, 1); return None
        return [val(et) for _ in range(n)] and None
    return rd(F[t])
assert f.read(4) == b'GGUF'; rd('I'); nt, nk = rd('Q'), rd('Q'); align = 32
for _ in range(nk):
    k = s(); v = val(rd('I'))
    if k == 'general.alignment': align = v
ti = []
for _ in range(nt):
    n = s(); dims = [rd('Q') for _ in range(rd('I'))]; ti.append((n, dims, rd('I'), rd('Q')))
base = (f.tell() + align - 1) // align * align
idx = open(os.path.join(out, pre + '.index.txt'), 'w')
for n, dims, t, off in ti:
    if not want: print(n, t, dims); continue
    if n not in want: continue
    cnt = 1
    for d in dims: cnt *= d
    nb = {0: cnt * 4, 1: cnt * 2, 8: cnt // 32 * 34, 12: cnt // 256 * 144, 13: cnt // 256 * 176, 14: cnt // 256 * 210}[t]     # F32, F16, Q8_0, Q4_K, Q5_K, Q6_K
    f.seek(base + off); open(os.path.join(out, pre + '.' + n + '.bin'), 'wb').write(f.read(nb))
    idx.write('%s %d %s %d\n' % (n, t, 'x'.join(map(str, dims)), nb)); print(n, t, dims, nb)
