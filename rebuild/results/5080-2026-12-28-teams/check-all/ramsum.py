# ramsum.py OUT: least free RAM and most pages written a second in ram.py's files
import sys
v = [l.split() for l in open(sys.argv[1]) if l.strip()]
free = [int(x[1]) for x in v]; prom = [int(x[2]) for x in v]
pg = []
for l in open(sys.argv[1] + '.pages', errors='replace'):
    p = l.strip().split(',')
    if len(p) == 2 and p[1].strip('"').replace('.', '').isdigit(): pg.append(float(p[1].strip('"')))
print('free RAM: %d MB at the start, least %d MB; Windows could still promise at least %d MB; pages written to the page file: most %.0f a second (%d seconds sampled)' % (free[0], min(free), min(prom), max(pg) if pg else -1, len(pg)))
