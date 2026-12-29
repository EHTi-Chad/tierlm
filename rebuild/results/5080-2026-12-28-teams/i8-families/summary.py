# summary.py NAME...: every timed read and reply of run.sh, off (I8=0) and on (I8=1), as tables for the README
import re, sys, glob, os
W = 'C:/dev/referee/i8-families/w/'
for n in sys.argv[1:]:
    print('\n###', n)
    for s in '01':
        for f in sorted(glob.glob(W + '%s.prof%s.err' % (n, s))):
            l = [x for x in open(f, errors='replace') if re.match(r'\[prefill\] \d+ tokens', x)]
            if l: print('stage times, I8=%s: %s' % (s, l[-1].strip()))
    rows = {}
    for f in sorted(glob.glob(W + n + '.sp[01].*.err')):
        s, r = re.search(r'\.sp([01])\.(\d+)\.err', f).groups()
        for x in open(f, errors='replace'):
            m = re.match(r'time: (first|again) (\d+) tokens ([\d.]+) s, (\d+) tok/s', x)
            if m and m.group(1) == 'again': rows.setdefault(int(m.group(2)), {}).setdefault((s, r), []).append(int(m.group(4)))
    for L in sorted(rows):
        d = rows[L]; av = {s: [v for k, vv in d.items() if k[0] == s for v in vv] for s in '01'}
        a, b = (sum(av[s]) / max(1, len(av[s])) for s in '01')
        print('| %d | %s | %s | %.0f | %.0f | %+.1f%% |' % (L, '; '.join('start %s: %s' % (k[1], ' '.join(map(str, v))) for k, v in sorted(d.items()) if k[0] == '0'),
              '; '.join('start %s: %s' % (k[1], ' '.join(map(str, v))) for k, v in sorted(d.items()) if k[0] == '1'), a, b, 100 * (b / a - 1) if a else 0))
    for f in sorted(glob.glob(W + n + '.rp[01].*.err')):
        s, r = re.search(r'\.rp([01])\.(\d+)\.err', f).groups(); t = open(f, errors='replace').read()
        p = re.search(r'time: prompt (\d+) tokens ([\d.]+) s', t); g = re.search(r'time: reply (\d+) tokens ([\d.]+) s', t)
        if p and g: print('reply I8=%s start %s: prompt %s tokens %.0f tok/s, then %s tokens at %.1f tok/s' % (s, r, p.group(1), int(p.group(1)) / float(p.group(2)), g.group(1), int(g.group(1)) / float(g.group(2))))
    for f in sorted(glob.glob(W + n + '.*.err')):
        for x in open(f, errors='replace'):
            if re.search(r"error|refus|isn't read|no room", x, re.I) and ' 0 refused' not in x: print('  ', os.path.basename(f), x.strip()[:200])
