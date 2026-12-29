# summ.py times TAG...: each run's repeat reads (tok/s) by prompt length, from C:/dev/referee/ahead/TAG.err
# summ.py prof TAG...: the stage times (ms) of each run's last 4,096-token piece and its timer lines
# summ.py sha TAG...: the sha256 of l-TAG.txt and how many lines; says which are the same as the first
import sys, re, hashlib, os
W = 'C:/dev/referee/ahead/'
mode, tags = sys.argv[1], sys.argv[2:]
if mode == 'times':
    for t in tags:
        d = {}
        for l in open(W + t + '.err', errors='replace'):
            m = re.match(r'time: again (\d+) tokens [\d.]+ s, (\d+) tok/s', l)
            if m: d.setdefault(int(m.group(1)), []).append(int(m.group(2)))
        print('%-16s' % t, ' | '.join('%d: %s' % (n, ' '.join('%d' % v for v in d[n])) for n in sorted(d)))
elif mode == 'prof':
    G = [('mixers', ('mix norm', 'mix down', 'mix z', 'mix up+gate', 'mixers', 'mixers and router')), ('DeltaNet in', ('DeltaNet in',)), ('DeltaNet', ('gdn prep', 'gdn scan', 'gdn conv', 'gdn norm', 'DeltaNet')),
         ('products out', ('products out',)), ('q, k, v', ('q, k, v',)), ('attention', ('attention in', 'qsa choice', 'qsa union', 'attention', 'gate row', 'router')), ('n-gram', ('n-gram',)),
         ('expert plan', ('expert plan',)), ('shared expert', ('shared expert',)), ('experts', ('experts',)), ('sum', ('shared expert, sum',)), ('rest', ('embedding', 'head'))]
    for t in tags:
        last = None; lines = []
        for l in open(W + t + '.err', errors='replace'):
            if re.match(r'\[prefill\] 4096 tokens:', l): last = l; lines = []
            elif l.startswith('[prefill]') and ('GB' in l or 'ahead' in l): lines.append(l.strip())
        if not last: print(t, 'no 4,096-token piece'); continue
        d = dict((k.strip(), float(v)) for k, v in re.findall(r'([A-Za-z][A-Za-z0-9 ,+-]*?) ([\d.]+)(?:,| ms)', last.split(':', 1)[1]))
        tot = d.pop('total')
        print('%-14s total %.1f | ' % (t, tot) + ', '.join('%s %.1f' % (g, sum(d.get(k, 0) for k in ks)) for g, ks in G))
        for l in lines[:3]: print('      ' + l[:330])
else:
    first = None
    for t in tags:
        f = W + 'l-' + t + '.txt'
        if not os.path.exists(f): print('%-16s missing' % t); continue
        b = open(f, 'rb').read(); h = hashlib.sha256(b).hexdigest()[:16]; first = first or h
        used = [l.strip() for l in open(W + 'l-' + t + '.err', errors='replace') if 'were read with' in l or 'not used' in l]
        print('%-16s %s %3d lines %s | %s' % (t, h, b.count(b'\n'), 'same as the first' if h == first else 'DIFFERENT', (used[-1][22:150] if used else 'no ahead line')))
