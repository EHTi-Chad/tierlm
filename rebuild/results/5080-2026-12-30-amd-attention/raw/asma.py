import re,sys
for a in sys.argv[1:]:
    s=open('C:/dev/referee/st/sta-%s.s'%a).read()
    for m in re.finditer(r'^(_ZN3tlm\w*(?:attn_st|score_st)\w*):.*?\n(.*?)^\.Lfunc_end',s,re.M|re.S):
        L=[l.strip().split(';')[0].strip() for l in m.group(2).split('\n')]; L=[l for l in L if l]; t=s[m.end():m.end()+9000]; g=lambda k:(re.search(k+r'\D+(\d+)',t) or [0,'?'])[1]
        # between the stage's put (after the loop's label) and its first tile: what is waited for
        f=next((i for i,l in enumerate(L) if l.startswith('v_wmma')),0); G=[i for i,l in enumerate(L[:f]) if l.startswith('global_load')]; w=[l for l in L[(G[-1] if G else 0):f] if 'loadcnt' in l or l.startswith('s_waitcnt')]
        print(a,m.group(1)[8:34],'instr',len(L),'wmma',sum(l.startswith('v_wmma') for l in L),'vgpr',g('next_free_vgpr'),'scratch',g('private_segment_fixed_size'),'group',g('group_segment_fixed_size'),'| after the last load before the first tile:',w)
