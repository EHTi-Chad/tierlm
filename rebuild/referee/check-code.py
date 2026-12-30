# check-code.py: every reply's code blocks: does Python parse, is the page's script right (node --check), are the fences closed
import glob,json,re,ast,subprocess,sys
sys.stdout.reconfigure(encoding='utf-8')
for f in sorted(glob.glob('C:/dev/referee/page-test/chats/**/chat.json',recursive=True)):
    d=json.load(open(f,encoding='utf-8')); n=f.replace('\\','/').split('/')[-2]
    for m in d.get('messages',[]):
        if m.get('role')!='assistant': continue
        t=m.get('content') or m.get('text') or ''
        bl=re.findall(r'^```(\w*)\n(.*?)^```',t,re.S|re.M); r=[]
        for l,c in bl:
            if l in('python','py'):
                try: ast.parse(c); r.append('py ok %d'%c.count('\n'))
                except SyntaxError as e: r.append('PY BAD line %s %s'%(e.lineno,e.msg))
            elif l=='html':
                for a,s in re.findall(r'<script([^>]*)>(.*?)</script>',c,re.S):
                    if not s.strip() or 'importmap' in a: continue
                    ext='mjs' if 'module' in a else 'js'; open('C:/dev/referee/page-test/_c.'+ext,'w',encoding='utf-8').write(s)
                    p=subprocess.run(['node','--check','C:/dev/referee/page-test/_c.'+ext],capture_output=True,text=True,encoding='utf-8')
                    r.append('js ok %d'%s.count('\n') if p.returncode==0 else 'JS BAD '+' | '.join(p.stderr.split('\n')[:5])[:300])
            elif l in('cpp','c++'): r.append('cpp %d lines'%c.count('\n'))
        print(n[-60:],'| chars',len(t),'| fences',t.count('```'),'| odd marks',t.count('\ufffd'),t.count('<think>'),'|',r,'| end',repr(t[-60:]))
