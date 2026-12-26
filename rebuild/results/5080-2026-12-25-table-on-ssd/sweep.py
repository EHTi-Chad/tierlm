# plans of one recorded load at other amounts of RAM: where the n-gram table goes, before and after
import subprocess,re,os
base=open('../ramfig/rec.txt').read();G=2**30
def plan(exe,txt,name):
    open(name,'w').write(txt);o=subprocess.run([exe,'--show',name],capture_output=True,text=True);
    i=re.findall(r'^ssd (\d+) (\d+) (\d+) (\d+)$',o.stdout,re.M);r=re.findall(r'^ram 1 (\d+) (\d+)$',o.stdout,re.M)
    if not i or not r: print(o.stdout[-300:],o.stderr[-300:])
    return i[-1],int(r[-1][0]),'round trip' in o.stderr
for total in (31.8,63.8):
  for free in (12,16,20,22,24,25,26,27,27.4,28,29,30,31,32,33,34,36,40,56):
    if free>total: continue
    c=re.sub(r'^ram \d+ \d+$','ram %d %d'%(free*G,total*G),base,count=1,flags=re.M)
    c=re.sub(r'^commit .*$','commit 1 %d %d'%((free+15)*G,(total+18)*G),c,count=1,flags=re.M)
    a=plan('./rep-old.exe',c,'s.txt');b=plan('./rep-new.exe',c,'s.txt')
    f=lambda x:'%s cold layers %s need %.1f pinned %s'%('SSD' if x[0][3]=='1' else 'RAM',x[0][2],x[1]/G,'yes' if free*G>=x[1]+8*G else 'NO ')
    print('total %.1f free %.1f | old %s | new %s%s%s'%(total,free,f(a),f(b),'  <- changed' if a[:2]!=b[:2] else '','  ROUND TRIP' if b[2] else ''))
