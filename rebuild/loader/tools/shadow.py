# rebuild/loader: S2 analysis (see README.md). Env: BASE_CPP (load.cpp at d1ed5db), AST_JSON, REFS_JSON.
import os
import re
src=open(os.environ.get('BASE_CPP','/tmp/base.cpp')).read().split('\n')
def strip(line):
    s=re.sub(r'"(\\.|[^"\\])*"','""',line)
    s=re.sub(r"'(\\.|[^'\\])*'","''",s)
    return s.split('//')[0]
P={'m':733,'device':734,'max_ctx':735,'split':800,'Source':803,'sources':804,'g':805,'g_owner':835,'bf16_conv':838,'bf16_to_q8':874,'arch':917,'hp':926,'MlaDerive':1213,'mla_derive':1214,'skip_load':1215,'InkPack':1220,'ink_packs':1221,'paths':1593,'opt_mtp':1651,'want_mtp':1731,'nl_all':1733,'ring_il':1786,'layer_mem':1790,'kv_ram_all':1823,'kv_part':1838,'G':1851,'cpu_buft':1853,'bufts':1854,'igpu_taken':1861,'on_cpu':1947,'kv_gpu':1948,'on_dev':1949,'HotSplit':1954,'HotLayer':1957,'hot_layers':1961,'E':1962,'usage_env':1963,'usage':1969,'use_hot':1973,'live':1974,'lend_gran':1976,'lend_alloc':1977,'lend_dev':1978,'LendTh':2000,'lend_th':2001,'lend_info':2002,'hot_ids':2003,'on_ssd':2255,'cold_inplace':2256,'ssd_set':2579,'copy_total':2580,'files':2766,'n_seq':3597,'backends':3636,'n_backends':3638,'offload':3656,'sched_bufts':3663}
for n,dl in P.items():
    for i in range(732,dl-1):
        s=strip(src[i])
        for mm in re.finditer(r'(?<![\w.>:])'+n+r'\b',s):
            print(n,'decl',dl,'used at',i+1,':',src[i].strip()[:120])
