# gguf_keys.py FILE [substring ...]: prints the header keys of a GGUF file (reads the header only; arrays are skipped)
import struct, sys
f = open(sys.argv[1], 'rb'); pats = sys.argv[2:]
def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def s(): return f.read(rd('Q')).decode('utf8', 'replace')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t in T: return rd(T[t])
    if t == 8: return s()
    if t == 9:
        et = rd('I'); n = rd('Q')
        if et in T: 
            sz = struct.calcsize('<' + T[et]); 
            if n <= 64: return [rd(T[et]) for _ in range(n)]
            f.seek(n * sz, 1); return '[%d]' % n
        for _ in range(n): val(et)
        return '[%d]' % n
assert f.read(4) == b'GGUF'; rd('I'); nt = rd('Q'); nk = rd('Q')
for _ in range(nk):
    k = s(); v = val(rd('I'))
    if not pats or any(p in k for p in pats): print(k, '=', str(v)[:300])
print('tensors', nt)
