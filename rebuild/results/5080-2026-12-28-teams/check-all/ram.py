# ram.py OUT: writes the PC's free RAM (MB), what Windows can still promise (MB) and the pages it has written to the page file since the start, twice a second, until OUT.stop exists.
import ctypes, sys, time, os
class MS(ctypes.Structure):
    _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'aev')]
class PI(ctypes.Structure):   # SYSTEM_PERFORMANCE_INFORMATION's start is not public: use the page-file figure of GlobalMemoryStatusEx and the counter below instead
    _fields_ = []
import subprocess
out = sys.argv[1]
f = open(out, 'w')
# pages written to the page file, from typeperf (one sample a second), beside
tp = subprocess.Popen(['typeperf', r'\Memory\Pages Output/sec', '-si', '1'], stdout=open(out + '.pages', 'w'), stderr=subprocess.DEVNULL, creationflags=0x08000000)
try:
    while not os.path.exists(out + '.stop'):
        m = MS(); m.len = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        f.write('%.1f %d %d\n' % (time.time(), m.ap >> 20, m.apf >> 20)); f.flush()
        time.sleep(0.5)
finally:
    tp.terminate(); os.remove(out + '.stop') if os.path.exists(out + '.stop') else None
