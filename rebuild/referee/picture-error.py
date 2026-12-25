# picture-error.py REF.f32 OUT.f32[,OUT2.f32] DIM: how far the words tierlm-vision made are from the reference: rms error / rms, and the worst word's
import sys,array,math
D=int(sys.argv[3]); r=array.array('f',open(sys.argv[1],'rb').read())
for f in sys.argv[2].split(','):
    o=array.array('f',open(f,'rb').read()); assert len(o)==len(r),(len(o),len(r)); worst=0; E=S=0
    for w in range(0,len(r),D):
        a=r[w:w+D]; b=o[w:w+D]; e=sum((x-y)**2 for x,y in zip(a,b)); s=sum(x*x for x in a); E+=e; S+=s; worst=max(worst,math.sqrt(e/s))
    print(f'{f:34s} error {math.sqrt(E/S):.5f}  worst word {worst:.5f}  nan {any(x!=x for x in o)}')
