# drops a file from Windows' memory: opened without buffering, when nobody else has it open
import ctypes,sys
k=ctypes.WinDLL('kernel32');k.CreateFileW.restype=ctypes.c_void_p
h=k.CreateFileW(sys.argv[1],0x80000000,1,None,3,0x20000000,None);print('cold' if h not in (None,2**64-1) else 'failed');k.CloseHandle(ctypes.c_void_p(h))
