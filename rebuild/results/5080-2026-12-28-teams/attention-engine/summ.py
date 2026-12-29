# summ.py: the tables of the README from the logs in this folder. python summ.py [prof TAG...] | [times TAG...]
import re, sys
D = sys.argv[0].replace('\\', '/').rsplit('/', 1)[0] if '/' in sys.argv[0].replace('\\', '/') else '.'
def stages(tag):
    out = []
    for l in open(f'{D}/{tag}.err'):
        if re.match(r'\[prefill\] \d+ tokens:', l):
            d = {k.strip(): float(v) for k, v in re.findall(r'([a-zA-Z+,\- ]+?) ([\d.]+),', l.split(':', 1)[1])}
            d['total'] = float(re.search(r'total ([\d.]+)', l).group(1)); d['n'] = int(l.split()[1]); out.append(d)
    return out
def times(tag):
    r = {}
    for l in open(f'{D}/{tag}.err'):
        m = re.match(r'time: (first|again) (\d+) tokens [\d.]+ s, (\d+) tok/s', l)
        if m and m.group(1) == 'again': r.setdefault(int(m.group(2)), []).append(int(m.group(3)))
    return r
if sys.argv[1] == 'prof':
    keys = ['attention in', 'qsa choice', 'qsa union', 'attention', 'gate row', 'total']
    for tag in sys.argv[2:]:
        print(tag)
        for i, d in enumerate(stages(tag)): print('  piece %2d (%d tokens): ' % (i, d['n']) + ', '.join('%s %.2f' % (k, d.get(k, 0)) for k in keys))
else:
    for tag in sys.argv[2:]:
        print(tag, '; '.join('%d: %s' % (n, ' '.join(map(str, v))) for n, v in times(tag).items()))
