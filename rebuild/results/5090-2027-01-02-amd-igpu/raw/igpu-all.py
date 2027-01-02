# igpu-all.py [NAME ...]: every model on G:\Models on the built-in Radeon, one at a time, small to large, through rebuild/referee/ab.py
# (--temp 0 --prompts sum,long). 128K f16 first; refused: 64K, 32K, 16K, 8K. Watches the PC's free RAM: under FLOOR for 20 s (file pages fill it during a load, and Windows takes them back), the run is stopped.
# OUT: C:/dev/referee/igpu/<name>/ (ab.py's work folder: log, replies), out.txt beside them, and all.txt.
import ctypes, os, subprocess, sys, time, traceback
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
REPO = 'C:/dev/tierlm-rebuild'; EXE = REPO + '/build-amd-igpu/tierlm-server.exe'; OUT = 'C:/dev/referee/igpu'
HIP = r'C:\rocm-sdk\Lib\site-packages\_rocm_sdk_core\bin'; FLOOR = 0.5; LIMIT = 90 * 60
SN, Q = 'SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-', 'unsloth/Qwen4-35B-A3B/'
M = [('qwen25vl', 'Qwen/Qwen2.5-VL-7B-Instruct/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf'),
('gemma4-e4b', 'unsloth/Gemma-4-E4B-it/gemma-4-E4B-it-Q4_K_M.gguf'),
('gemma3-12', 'unsloth/Gemma-3-12b-it/gemma-3-12b-it-Q4_K_M.gguf'),
('sn-q8', SN + 'Q8_0.gguf'),
('moonlight', 'mmnga/Moonlight-16B-A3B-Instruct/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf'),
('oss20', 'openai/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf'),
('oss20-b', 'bartowski/gpt-oss-20b/openai_gpt-oss-20b-MXFP4.gguf'),
('coder14', 'Qwen/Qwen2.5-Coder-14B-Instruct/Qwen2.5-Coder-14B-Instruct-Q6_K.gguf'),
('q38-q3', 'unsloth/Qwen3.8-27B/Qwen3.8-27B-Q3_K_S.gguf'),
('gemma4-26', 'unsloth/Gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf'),
('sn-bf16', SN + 'BF16.gguf'),
('qwen36', 'Qwen/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf'),
('bolt', 'nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf'),
('q38-q6', 'unsloth/Qwen3.8-27B/Qwen3.8-27B-Q6_K.gguf'),
('inkling2', 'unsloth/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf'),
('q38-q8', 'unsloth/Qwen3.8-27B/Qwen3.8-27B-UD-Q8_K_L.gguf'),
('q4-iq3', Q + 'UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'),
('q4-xl', Q + 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'),
('q4-gsq', 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf'),
('nvfp4', 'nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf'),
('nemochonk', 'unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf'),
('oss120', 'openai/gpt-oss-120b/MXFP4/gpt-oss-120b-MXFP4-00001-of-00002.gguf'),
('q8-xl', Q + 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf'),
('super', 'nvidia/Nemotron-3.5-Super-VL-120B-A12B/Q4_K_M/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_K_M-00001-of-00002.gguf'),
('flash-iq3', 'unsloth/Qwen3.8-Flash-Next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf'),
('v4', 'unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf'),
('flash-q4', 'unsloth/Qwen3.8-Flash-Next/Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf')]


class MS(ctypes.Structure):
    _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in 'total avail tpage apage tvirt avirt ext'.split()]


def free_gb():
    m = MS(); m.len = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2**30


def say(s):
    print(s, flush=True); open(OUT + '/all.txt', 'a', encoding='utf-8').write(s + '\n')


def run(name, f, ctx):
    w = '%s/%s' % (OUT, name); os.makedirs(w, exist_ok=True); op = w + '/out.txt'
    env = dict(os.environ, MODELS='G:/Models', AB_WORK=w, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', PATH=HIP + ';' + os.environ['PATH'])
    o = open(op, 'w', encoding='utf-8'); t0 = time.time(); low = free_gb(); under = 0; why = ''
    p = subprocess.Popen([sys.executable, REPO + '/rebuild/referee/ab.py', EXE, f, 'ctx=%d' % ctx, '--set', 'amd', '--temp', '0', '--prompts', 'sum,long', '--n', '250'], env=env, stdout=o, stderr=o, cwd=w)
    while p.poll() is None:
        time.sleep(1); g = free_gb(); low = min(low, g); under = under + 1 if g < FLOOR else 0
        if under >= 20: why = 'STOPPED: the PC had under %.1f GB of RAM free' % FLOOR
        if time.time() - t0 > LIMIT: why = 'STOPPED: over %d minutes' % (LIMIT // 60)
        if why: subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True); p.wait(); break   # (this run's own processes only)
    o.close(); t = open(op, encoding='utf-8', errors='replace').read()
    return t, why, low, time.time() - t0


os.makedirs(OUT, exist_ok=True)
for name, f in M:
    if sys.argv[1:] and name not in sys.argv[1:]: continue
    for ctx in (131072, 65536, 32768, 16384, 8192):
        say('=== %s, context %d, free RAM before %.1f GB' % (name, ctx, free_gb()))
        t = ''
        try:
            t, why, low, s = run(name, f, ctx)
            say(t.strip()); say('--- %s %.0f s, least free RAM %.1f GB' % (why or 'ended', s, low))
            for q in ('sum', 'long'):
                rp = '%s/%s/amd-1-%s.txt' % (OUT, name, q)
                if 'LOAD FAILED' not in t and os.path.exists(rp): say('--- %s:\n%s' % (q, open(rp, encoding='utf-8', errors='replace').read().strip()))
            time.sleep(3)
        except Exception: say('--- RUNNER Error\n' + traceback.format_exc())   # (this script's own trouble: on to the next model)
        if 'LOAD FAILED' not in t: break
say('ALL DONE')
