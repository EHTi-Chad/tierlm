import ctypes,sys,time
k=ctypes.windll.kernel32; k.VirtualAlloc.restype=ctypes.c_void_p; k.VirtualAlloc.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_ulong,ctypes.c_ulong]
p=k.VirtualAlloc(None,int(float(sys.argv[1])*1e9),0x3000,4); print('holding',sys.argv[1],bool(p),flush=True); time.sleep(float(sys.argv[2]))
