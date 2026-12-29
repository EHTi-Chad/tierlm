# times.py TAG...: the repeat reads' tok/s by length and their mean, and the least free RAM, from C:/dev/referee/check2/TAG.err (or DIR)
import os, re, sys
D = os.environ.get('DIR', 'C:/dev/referee/check2')
for tag in sys.argv[1:]:
    r = {}; first = {}; ram = ''; lock = ''
    try: f = open(f'{D}/{tag}.err', errors='replace')
    except OSError: print(tag, 'no log'); continue
    for l in f:
        m = re.match(r'time: (first|again) (\d+) tokens [\d.]+ s, (\d+) tok/s', l)
        if m and m.group(1) == 'again': r.setdefault(int(m.group(2)), []).append(int(m.group(3)))
        if m and m.group(1) == 'first': first[int(m.group(2))] = int(m.group(3))
        m = re.match(r'free RAM: (\d+) MB at the start, least (\d+) MB.*most (-?\d+) a second', l)
        if m: ram = ' | free RAM %s -> least %s MB, pages written most %s/s' % m.groups()
        if 'page-locked (' in l or 'weights pinned' in l or 'pinning failed' in l or "can't promise" in l: lock = ' | ' + l.strip()[:110]
    print('%-10s' % tag, '; '.join('%d: %s (mean %.0f; first %s)' % (n, ' '.join(map(str, v)), sum(v) / len(v), first.get(n)) for n, v in r.items()) + ram + lock)
