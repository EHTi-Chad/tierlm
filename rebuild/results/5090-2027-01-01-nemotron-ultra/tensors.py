import struct,sys,glob,re,collections
T={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
Q={0:('F32',1,4),1:('F16',1,2),2:('Q4_0',32,18),8:('Q8_0',32,34),10:('Q2_K',256,84),11:('Q3_K',256,110),12:('Q4_K',256,144),13:('Q5_K',256,176),14:('Q6_K',256,210),15:('Q8_K',256,292),16:('IQ2_XXS',256,66),17:('IQ2_XS',256,74),18:('IQ3_XXS',256,104),19:('IQ1_S',256,56),20:('IQ4_NL',32,18),21:('IQ3_S',256,110),22:('IQ2_S',256,82),23:('IQ4_XS',256,136),29:('IQ1_M',256,64),30:('BF16',1,2)}
k=collections.defaultdict(lambda:[0,0]); first={}
for p in sorted(glob.glob(sys.argv[1]+'/*.gguf')):
    f=open(p,'rb'); R=lambda c:struct.unpack('<'+c,f.read(struct.calcsize(c)))[0]
    f.read(4); R('I'); nt,nk=R('Q'),R('Q'); s=lambda:f.read(R('Q')).decode('utf-8','replace')
    def v(t):
        if t==8: return s()
        if t==9:
            e,n=R('I'),R('Q'); return [v(e) for _ in range(n)]
        return R(T[t])
    for _ in range(nk): s(); v(R('I'))
    for _ in range(nt):
        n=s(); d=[R('Q') for _ in range(R('I'))]; t=R('I'); R('Q'); q=Q[t]; c=1
        for x in d: c*=x
        g=re.sub(r'blk\.\d+\.','',n); k[(g,q[0])][0]+=c//q[1]*q[2]; k[(g,q[0])][1]+=1; first.setdefault((g,q[0]),d)
ex=sum(b for (g,_),(b,n) in k.items() if '_exps' in g); al=sum(b for b,n in k.values())
for (g,q),(b,n) in sorted(k.items(),key=lambda x:-x[1][0]): print('%9.3f GB %4d %-8s %-32s %s'%(b/1e9,n,q,g,first[(g,q)]))
print('experts %.1f GB, everything else %.1f GB'%(ex/1e9,(al-ex)/1e9))
