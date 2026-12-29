# kl.py EXACT.bin IDS OFF.txt ON.txt [more.txt ...]: each output's own distance from the exact answer at every prompt length (as plain_ref scores it: KL over the exact
# answer's 50 likeliest words), then the pairs: second minus first, its standard error, at how many lengths each is nearer, and what happened where the first word differs
import sys, array, math, os
ex, idf, files = sys.argv[1], sys.argv[2], sys.argv[3:]
N = len(open(idf).read().split()); W = os.path.getsize(ex) // 4 // N
def rd(f):
    o = {}
    for l in open(f):
        p = l.split()
        if len(p) > 2 and p[0].isdigit() and ':' in p[1]: o[int(p[0])] = {int(a): float(b) for a, b in (x.split(':') for x in p[1:])}
    return o
outs = [rd(f) for f in files]; pos = sorted(set.intersection(*(set(o) for o in outs)))
res = {f: [] for f in files}; raw = {f: [] for f in files}; tops = {f: 0 for f in files}; notes = []
with open(ex, 'rb') as fh:
    for c in pos:
        fh.seek(c * W * 4); a = array.array('f'); a.fromfile(fh, W)
        m = max(a); s = math.log(sum(math.exp(v - m) for v in a)); order = sorted(range(W), key=a.__getitem__, reverse=True)[:50]
        lp = [a[i] - m - s for i in order]
        for f, o in zip(files, outs):
            P = o[c]; lo = min(min(P.values()), 0) - 1
            raw[f].append(sum(math.exp(v) * (v - P.get(i, lo)) for i, v in zip(order, lp)))
            # the same over the 50 words and "every other word" as a 51st: a true distance, never below 0 (plain_ref's sum can be, as it leaves the rest out)
            pr = max(1e-12, 1 - sum(math.exp(v) for v in lp)); qr = max(1e-12, 1 - sum(math.exp(P.get(i, lo)) for i in order))
            res[f].append(raw[f][-1] + pr * (math.log(pr) - math.log(qr)))
            t = max(P, key=P.get); tops[f] += t == order[0]
            if t != order[0]: notes.append('%s at %d: its first word %d, the exact one %d (exact chances %.3f and %.3f)' % (os.path.basename(f), c + 1, t, order[0], math.exp(lp[0]), math.exp(a[t] - m - s)))
for f in files:
    v = sorted(res[f]); n = len(v)
    print('%-18s %d lengths (%d to %d tokens): mean %.5f median %.5f 90%% %.5f worst %.4f; same first word as exact %d of %d; plain_ref\'s score: mean %.5f' % (os.path.basename(f), n, pos[0] + 1, pos[-1] + 1, sum(v) / n, v[n // 2], v[n * 9 // 10], v[-1], tops[f], n, sum(raw[f]) / n))
for f in files[1:]:
    d = [y - x for x, y in zip(res[files[0]], res[f])]; n = len(d); m = sum(d) / n; se = (sum((x - m) ** 2 for x in d) / n / (n - 1)) ** .5
    print('%s minus %s: %+.5f (standard error %.5f); nearer the exact answer at %d of %d lengths' % (os.path.basename(f), os.path.basename(files[0]), m, se, sum(x < 0 for x in d), n))
for x in notes: print(' ', x)
if os.environ.get('ROWS'):
    for i, c in enumerate(pos): print(c + 1, ' '.join('%.5f' % res[f][i] for f in files))
