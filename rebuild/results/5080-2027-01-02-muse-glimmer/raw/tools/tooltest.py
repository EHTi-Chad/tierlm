# tooltest.py: Muse on our server through the OpenAI API with one tool: a call, its result sent back, the final answer. Greedy.
import json, os, subprocess, sys, time, urllib.request
REPO='C:/dev/tierlm-rebuild'; W='C:/dev/referee/muse-tools'; U='http://127.0.0.1:8047'
e=dict(os.environ, TIERLM_MUSE='1', TIERLM_PROMPT_DIR=W+'/prompts'); os.makedirs(W+'/prompts',exist_ok=True)
log=open(W+'/server.log','w')
p=subprocess.Popen([REPO+'/build-release/tierlm-server.exe','--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',W+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=W,env=e,stdout=log,stderr=log,creationflags=0x08000000)
def post(path,b,t=900): return json.loads(urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t).read())
try:
    for _ in range(60):
        try: urllib.request.urlopen(U+'/api/status',timeout=2); break
        except Exception: time.sleep(1)
    post('/api/load',{'model':'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf','ctx':131072,'kv_type':'f16'})
    tools=[{'type':'function','function':{'name':'get_weather','description':'Current weather for a city.','parameters':{'type':'object','properties':{'city':{'type':'string'},'days':{'type':'integer'},'units':{'type':'string','enum':['c','f']}},'required':['city']}}}]
    msgs=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'What is the weather in Toronto for the next 3 days, in celsius? Use the tool.'}]
    r=post('/v1/chat/completions',{'messages':msgs,'tools':tools,'temperature':0,'max_tokens':600,'reasoning_effort':'low'})
    m=r['choices'][0]['message']; print('1:',json.dumps(m)[:1500]); print('finish:',r['choices'][0].get('finish_reason'))
    if m.get('tool_calls'):
        msgs.append(m); msgs.append({'role':'tool','tool_call_id':m['tool_calls'][0].get('id',''),'content':'{"city":"Toronto","days":[{"high":-2,"low":-9,"sky":"snow"},{"high":0,"low":-6,"sky":"cloud"},{"high":1,"low":-4,"sky":"sun"}]}'})
        r=post('/v1/chat/completions',{'messages':msgs,'tools':tools,'temperature':0,'max_tokens':600,'reasoning_effort':'low'})
        print('2:',json.dumps(r['choices'][0]['message'])[:1500]); print('finish:',r['choices'][0].get('finish_reason'))
finally:
    p.terminate()
