import re,sys
for a in sys.argv[1:]:
    s=open('C:/dev/referee/st/st-%s.s'%a).read()
    for m in re.finditer(r'^(_ZN3tlm9k_gemm_st\w+):.*?\n(.*?)^\.Lfunc_end',s,re.M|re.S):
        L=[l.strip().split(';')[0].strip() for l in m.group(2).split('\n')]; L=[l for l in L if l]
        t=s[m.end():m.end()+9000]; g=lambda k:(re.search(k+r'\D+(\d+)',t) or [0,'?'])[1]
        # what is waited for between the stage's global loads and its first tile
        i=max(k for k,l in enumerate(L) if l.startswith('global_load')) if any(l.startswith('global_load') for l in L) else 0
        w=[]
        for l in L[i+1:]:
            if l.startswith('v_wmma'): break
            if l.startswith('s_wait_loadcnt') or l.startswith('s_waitcnt'): w.append(l)
        print(a,m.group(1)[18:36],'instr',len(L),'wmma',sum(l.startswith('v_wmma') for l in L),'vgpr',g('next_free_vgpr'),'scratch',g('private_segment_fixed_size'),'| waits before the first tile:',w)
