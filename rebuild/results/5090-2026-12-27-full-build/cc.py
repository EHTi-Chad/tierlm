# cc.py FILE...: takes the C++ blocks out of complete replies and lets MSVC check them (errors counted)
import sys,re,subprocess,os,glob
vc=(glob.glob(r'C:\Program Files*\Microsoft Visual Studio\2022\*\VC\Auxiliary\Build\vcvars64.bat')+[None])[0]
if not vc: sys.exit('no vcvars')
os.makedirs('cc',exist_ok=True); names=[]
for f in sys.argv[1:]:
    t=open(f,encoding='utf-8').read(); b=re.findall(r'```(?:cpp|c\+\+|C\+\+)?[ \t]*\n(.*?)(?:```|\Z)',t,re.S)
    if not b: print(f,'no code block'); continue
    n='cc/'+os.path.basename(f)[:-4]+'.cpp'; open(n,'w',encoding='utf-8').write(max(b,key=len)); names.append(n)
open('cc/run.bat','w').write('@call "%s" >nul\n'%vc+''.join('@cl /nologo /utf-8 /std:c++20 /EHsc /Zs %s > %s.log 2>&1\n'%(n.replace('/','\\'),n.replace('/','\\')) for n in names))
subprocess.run(['cmd','/c','cc\\run.bat'])
for n in names:
    e=[l for l in open(n+'.log',encoding='utf-8',errors='replace') if ' error ' in l]
    print('%-28s %4d lines %4d errors  %s'%(n[3:],sum(1 for _ in open(n,encoding='utf-8')),len(e),e[0].strip()[-110:] if e else ''))
