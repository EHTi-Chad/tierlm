# summ.py prof PIECE TAG...: the stage times (ms) of piece PIECE (0 = the first [prefill] line of the log) of each TAG.err, side by side.
# summ.py times TAG...: the repeat reads' tok/s by length, and their mean. Logs in C:/dev/referee/integ2 (or DIR from the environment).
import os, re, sys
D = os.environ.get('DIR', 'C:/dev/referee/integ2')
def stages(tag):
    out = []
    for l in open(f'{D}/{tag}.err', errors='replace'):
        if re.match(r'\[prefill\] \d+ tokens:', l):
            d = {k.strip(): float(v) for k, v in re.findall(r"([a-zA-Z+,\-' 0-9]+?) ([\d.]+),", l.split(':', 1)[1])}
            d['total'] = float(re.search(r'total ([\d.]+)', l).group(1)); d['tokens'] = int(l.split()[1]); out.append(d)
    return out
def times(tag):
    r = {}
    for l in open(f'{D}/{tag}.err', errors='replace'):
        m = re.match(r'time: (first|again) (\d+) tokens [\d.]+ s, (\d+) tok/s', l)
        if m and m.group(1) == 'again': r.setdefault(int(m.group(2)), []).append(int(m.group(3)))
    return r
if sys.argv[1] == 'prof':
    i = int(sys.argv[2]); tags = sys.argv[3:]; S = [stages(t) for t in tags]; keys = []
    for s in S:
        for k in s[i]:
            if k not in keys: keys.append(k)
    print('%-22s' % 'stage' + ''.join('%14s' % t for t in tags))
    for k in keys: print('%-22s' % k + ''.join(('%14.2f' % s[i][k]) if k in s[i] else '%14s' % '-' for s in S))
else:
    for tag in sys.argv[2:]:
        print(tag, '; '.join('%d: %s (mean %.0f)' % (n, ' '.join(map(str, v)), sum(v) / len(v)) for n, v in times(tag).items()))
