# table.py TAG...: from C:/dev/referee/ramx/TAG.err: tok/s of the "again" reads by prompt length (least to most), and for the last piece of 1,024 and of 4,096 tokens
# the timer's "expert plan", "experts" and total ms with the GB copied; the lock lines; free RAM.
import re, sys, collections
for t in sys.argv[1:]:
    try: L = open('C:/dev/referee/ramx/%s.err' % t, errors='replace').read().split('\n')
    except OSError: print(t, 'no log'); continue
    sp = collections.defaultdict(list); st = {}; last = None; gb = {}
    for l in L:
        m = re.match(r'time: again (\d+) tokens [\d.]+ s, (\d+) tok/s', l)
        if m: sp[int(m.group(1))].append(int(m.group(2)))
        m = re.match(r'\[prefill\] (\d+) tokens:.* expert plan ([\d.]+),.*? experts ([\d.]+),.* total ([\d.]+) ms', l)
        if m: last = int(m.group(1)); st[last] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        m = re.match(r'\[prefill\] ([\d.]+) GB of experts copied from RAM', l)
        if m and last: gb[last] = [m.group(1)]
        m = re.match(r'\[prefill\] ([\d.]+) GB from page-locked RAM, ([\d.]+) GB staged by (\d+) threads at ([\d.]+) GB/s(.*)', l)
        if m and last: gb[last].append('%s locked, %s staged at %s GB/s%s' % (m.group(1), m.group(2), m.group(4), m.group(5)))
    print('%-14s ' % t + '; '.join('%d: %s' % (k, ' '.join(map(str, v))) for k, v in sorted(sp.items())))
    for k in (1024, 4096):
        if k in st: print('    a %d piece: expert plan %.0f, experts %.0f, total %.0f ms; %s GB copied%s' % ((k,) + st[k] + (gb.get(k, ['?'])[0], ' (' + gb[k][1] + ')' if len(gb.get(k, [])) > 1 else '')))
    for l in L:
        if re.search(r'page-locked|weights pinned|free RAM|RAM pool: .* of the|RAM: .*refused|lock request|couldn.t pin|16 tokens at a time', l) and not l.startswith('[prefill]'): print('    ' + l[:215])
