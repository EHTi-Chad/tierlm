# Crude C++ function/class index with line ranges (used to build MAP.md). Usage: python3 -I cxx_index.py FILE
# Tracks brace depth with strings, comments and preprocessor lines blanked; good enough for tierlm's style, not a parser.
import sys,re
# crude C++ top-level / class-level function extractor: tracks brace depth, strips strings/comments
def strip(src):
    out=[];i=0;n=len(src);
    while i<n:
        c=src[i]
        if src.startswith('//',i):
            j=src.find('\n',i); j=n if j<0 else j; out.append(' '*(j-i)); i=j; continue
        if src.startswith('/*',i):
            j=src.find('*/',i+2); j=n if j<0 else j+2; out.append(re.sub(r'[^\n]',' ',src[i:j])); i=j; continue
        if src.startswith('R"',i):
            m=re.match(r'R"([^(]*)\(',src[i:])
            if m:
                end=')'+m.group(1)+'"'; j=src.find(end,i); j=n if j<0 else j+len(end)
                out.append(re.sub(r'[^\n]',' ',src[i:j])); i=j; continue
        if c in '"\'':
            j=i+1
            while j<n and src[j]!=c:
                if src[j]=='\\': j+=1
                j+=1
            out.append(c+re.sub(r'[^\n]',' ',src[i+1:j])+c); i=j+1; continue
        out.append(c); i+=1
    return ''.join(out)
f=sys.argv[1]; src=open(f,encoding='utf-8',errors='replace').read(); s=strip(src)
s='\n'.join(('' if l.lstrip().startswith('#') else l) for l in s.split('\n'))
lines=s.split('\n'); orig=src.split('\n')
depth=0; stack=[]  # (kind,name,startline,depth)
lineno_of=[0]; 
pos=0; ln=1; buf_start=0
# iterate chars
results=[]
last_stmt_start=0
i=0; L=len(s); line=1; stmt_line=1; stmt_buf=''
ns_depths=set()
while i<L:
    c=s[i]
    if c=='\n': line+=1
    if c=='{':
        head=stmt_buf.strip()
        kind=None;name=None
        h=' '.join(head.split())
        if re.match(r'^(namespace\b|extern "C")',h) or h.startswith('namespace') or h.startswith('extern'):
            kind='ns'
        elif re.match(r'^(template\s*<.*>\s*)?(struct|class|union|enum)\b',h) and '(' not in h.split('{')[0][:h.find(':') if ':' in h else len(h)]:
            m=re.match(r'^(?:template\s*<.*>\s*)?(?:struct|class|union|enum(?:\s+class)?)\s+([\w:]+)?',h); kind='type'; name=m.group(1) if m else '?'
        else:
            m=re.search(r'([~\w:]+(?:operator\s*[^\s(]+)?)\s*\((?:[^()]|\([^()]*\))*\)\s*(const)?\s*(noexcept)?\s*(override)?\s*(->[^{]*)?(:[^{]*)?$',h)
            if m and not re.match(r'^(if|for|while|switch|catch|return|else|do)\b',h) and m.group(1) not in ('if','for','while','switch','catch','sizeof','return'):
                # only count when parent is ns/type/top
                if all(k in('ns','type') for k,_,_ in stack):
                    kind='fn'; name=m.group(1)
        stack.append((kind or 'blk',name,stmt_line))
        stmt_buf=''; stmt_line=line
    elif c=='}':
        if stack:
            k,nm,st=stack.pop()
            if k in('fn','type') and all(kk in('ns','type') for kk,_,_ in stack):
                parent='::'.join(n for kk,n,_ in stack if kk=='type' and n)
                results.append((st,line,k,(parent+'::' if parent and k=='fn' else '')+(nm or '?')))
        stmt_buf=''; stmt_line=line
    elif c==';':
        stmt_buf=''; stmt_line=line
    else:
        if not stmt_buf.strip() and not c.isspace(): stmt_line=line
        stmt_buf+=c
    i+=1
results.sort()
for st,en,k,nm in results:
    if k=='type' and en-st<3: continue
    print(f"{st}-{en}\t{en-st+1}\t{k}\t{nm}")
