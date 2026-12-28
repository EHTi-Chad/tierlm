import ctypes,time
k=ctypes.windll.kernel32; k.VirtualAlloc.restype=ctypes.c_void_p; k.VirtualAlloc.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_ulong,ctypes.c_ulong]; k.VirtualFree.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_ulong]
class MS(ctypes.Structure): _fields_=[('l',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in 'tp ap tpf apf tv av ae'.split()]
def lim():
    m=MS(); m.l=ctypes.sizeof(m); k.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf/1e9,m.tpf/1e9
print('start %.1f of %.1f'%lim()); w=int(84e9); t=time.time(); p=k.VirtualAlloc(None,w,0x3000,4); print('asked 84 GB:',bool(p),'%.2f s, limit %.1f'%(time.time()-t,lim()[1])); k.VirtualFree(p,0,0x8000); t=time.time(); last=0
while time.time()-t<25:
    l=lim()[1]
    if abs(l-last)>.05: print('%.2f s after: limit %.1f'%(time.time()-t,l)); last=l
    time.sleep(.02)
