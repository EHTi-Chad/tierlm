# eater.py MB SECONDS: another program that takes card memory: allocates and fills MB on the card, holds it, gives it back (driver API, nothing of tierlm's)
import ctypes as c,sys,time
d=c.WinDLL('nvcuda.dll'); mb=int(sys.argv[1]); s=float(sys.argv[2]); x=c.c_void_p(); dev=c.c_int(); f=c.c_size_t(); t=c.c_size_t()
def ck(r,w):
    if r: print(time.strftime('%H:%M:%S'),'eater:',w,'failed',r,flush=True); sys.exit(1)
ck(d.cuInit(0),'init'); ck(d.cuDeviceGet(c.byref(dev),0),'device'); ck(d.cuCtxCreate_v2(c.byref(x),0,dev),'context')
def free(): d.cuMemGetInfo_v2(c.byref(f),c.byref(t)); return f.value>>20
b=free(); t0=time.time(); ps=[]
for i in range(max(1,mb//64)):
    p=c.c_uint64(); ck(d.cuMemAlloc_v2(c.byref(p),c.c_size_t(64<<20)),'memory'); ck(d.cuMemsetD8_v2(p,c.c_ubyte(1),c.c_size_t(64<<20)),'fill'); ps.append(p)
d.cuCtxSynchronize(); print(time.strftime('%H:%M:%S'),'eater: took %d MB in %.0f ms; free before %d, after %d'%(len(ps)*64,1000*(time.time()-t0),b,free()),flush=True)
for _ in range(int(s*2)): time.sleep(.5); print(time.strftime('%H:%M:%S'),'eater: free',free(),flush=True)
for p in ps: d.cuMemFree_v2(p)
print(time.strftime('%H:%M:%S'),'eater: gone',flush=True)
