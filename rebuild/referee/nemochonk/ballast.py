# holds N GB of this PC's RAM locked, so a test sees a smaller PC; ends when the file ballast.stop appears (or after 40 minutes)
import ctypes as C,sys,time,os
k=C.WinDLL('kernel32',use_last_error=True); gb=float(sys.argv[1]); D=os.path.dirname(os.path.abspath(__file__)); f=D+'/ballast.stop'
if os.path.exists(f): os.remove(f)
k.VirtualAlloc.restype=C.c_void_p; k.VirtualAlloc.argtypes=[C.c_void_p,C.c_size_t,C.c_uint,C.c_uint]; k.VirtualLock.argtypes=[C.c_void_p,C.c_size_t]; k.GetCurrentProcess.restype=C.c_void_p
k.SetProcessWorkingSetSize.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t]
n=int(gb*2**30); print('ws',k.SetProcessWorkingSetSize(k.GetCurrentProcess(),n+(256<<20),n+(512<<20)),C.get_last_error())
st=1<<30; got=0
for i in range(int(gb)):
    p=k.VirtualAlloc(None,st,0x3000,4)
    if not p or not k.VirtualLock(p,st): print('stopped at',i,C.get_last_error()); break
    got+=1
print('locked',got,'GB',flush=True); t=time.time()
while not os.path.exists(f) and time.time()-t<2400: time.sleep(1)
