"""What the results were measured on: the PC, the driver, the CUDA or ROCm toolkit, the build."""
import json
import os
import platform
import re
import subprocess


def _out(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_state():
    """Name, driver, memory, temperature, clocks and what else is using the GPU, from nvidia-smi."""
    q = _out(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate",
              "--format=csv,noheader,nounits"])
    gpus = []
    for line in q.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 9:
            gpus.append({"name": f[0], "driver": f[1], "mem_total_mib": f[2], "mem_used_mib": f[3], "temp_c": f[4],
                         "sm_clock_mhz": f[5], "mem_clock_mhz": f[6], "power_w": f[7], "pstate": f[8]})
    apps = []
    for line in _out(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 3:
            apps.append({"pid": f[0], "process": f[1], "mib": f[2]})
    cuda_drv = ""
    m = re.search(r"CUDA Version:\s*([\d.]+)", _out(["nvidia-smi"]))
    if m:
        cuda_drv = m.group(1)
    if not gpus:
        gpus = rocm_gpus()
    return {"gpus": gpus, "other_processes": apps, "driver_cuda": cuda_drv}


def rocm_gpus():
    """AMD cards from rocm-smi (gate.sh on the AMD tester): name, VRAM total/used, temperature, as far as it says."""
    txt = _out(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showtemp", "--showdriverversion", "--json"])
    try:
        d = json.loads(txt) if txt else {}
    except ValueError:
        return []
    out = []
    for card, v in sorted(d.items()):
        if not card.startswith("card") or not isinstance(v, dict):
            continue
        get = lambda *keys: next((str(v[k]) for k in v if any(x.lower() in k.lower() for x in keys)), "")  # noqa: E731
        mib = lambda b: str(int(b) // 1048576) if b.isdigit() else b  # noqa: E731
        out.append({"name": get("Card Series", "Card model") or card, "driver": (d.get("system") or {}).get("Driver version", ""),
                    "mem_total_mib": mib(get("Total Memory")), "mem_used_mib": mib(get("Total Used Memory")),
                    "temp_c": get("Temperature (Sensor edge)", "Temperature"), "backend": "rocm"})
    return out


def cpu_ram():
    info = {"cpu": platform.processor(), "os": platform.platform(), "ram_gib": None}
    if os.name == "nt":
        ps = _out(["powershell", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
                   "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); "
                   "(Get-CimInstance Win32_PhysicalMemory | Select-Object -First 1).ConfiguredClockSpeed"])
        lines = ps.splitlines()
        if lines:
            info["cpu"] = lines[0].strip()
        if len(lines) > 1:
            info["ram_gib"] = lines[1].strip()
        if len(lines) > 2:
            info["ram_mts"] = lines[2].strip()
    else:
        try:
            with open("/proc/cpuinfo") as f:
                m = re.search(r"model name\s*:\s*(.+)", f.read())
                if m:
                    info["cpu"] = m.group(1)
            with open("/proc/meminfo") as f:
                m = re.search(r"MemTotal:\s*(\d+)", f.read())
                if m:
                    info["ram_gib"] = "%.1f" % (int(m.group(1)) / 1048576)
        except OSError:
            pass
    return info


def build_info(src_dir, bin_dir):
    info = {"src": src_dir, "bin": bin_dir}
    if src_dir and os.path.isdir(src_dir):
        info["commit"] = _out(["git", "-C", src_dir, "rev-parse", "HEAD"])
        info["branch"] = _out(["git", "-C", src_dir, "rev-parse", "--abbrev-ref", "HEAD"])
        info["subject"] = _out(["git", "-C", src_dir, "log", "-1", "--format=%s"])
        info["dirty"] = bool(_out(["git", "-C", src_dir, "status", "--porcelain", "--untracked-files=no"]))
        info["ggml"] = _out(["git", "-C", os.path.join(src_dir, "third_party", "ggml"), "rev-parse", "--short", "HEAD"])
    cache = os.path.join(bin_dir or "", "CMakeCache.txt")
    if os.path.isfile(cache):
        with open(cache, encoding="utf-8", errors="replace") as f:
            txt = f.read()
        for key in ("CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER", "TIERLM_CUDA", "CMAKE_CXX_COMPILER", "CMAKE_GENERATOR",
                    "GGML_HIP", "AMDGPU_TARGETS", "GPU_TARGETS", "CMAKE_HIP_COMPILER", "CMAKE_HIP_ARCHITECTURES"):
            m = re.search(r"^%s:[A-Z]+=(.*)$" % key, txt, re.M)
            if m:
                info[key] = m.group(1)
        nvcc = info.get("CMAKE_CUDA_COMPILER")
        if nvcc and os.path.isfile(nvcc):
            m = re.search(r"release ([\d.]+), V([\d.]+)", _out([nvcc, "--version"]))
            if m:
                info["cuda_toolkit"] = m.group(2)
    return info


def keep_awake():
    """Asks Windows not to sleep while this process runs (cleared automatically when it ends; no setting changes)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except (AttributeError, OSError):
        return False
