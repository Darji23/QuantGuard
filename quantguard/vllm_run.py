"""Launch the vLLM worker in a subprocess and keep the log lines that say which kernels actually ran."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

LOG_KEYS = ("Using", "kernel", "Kernel", "Selected", "quantiz", "KV cache", "kv_cache", "Model loading took",
            "backend", "Marlin", "emulat", "FP4", "fp4", "FP8", "fp8", "not supported", "Error", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_worker(spec, label, timeout=3600, show=True):
    d = Path(tempfile.mkdtemp(prefix="qg_vllm_"))
    spec_p, out_p = d / "spec.json", d / "out.json"
    spec_p.write_text(json.dumps(spec))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "quantguard.vllm_worker", "--spec", str(spec_p), "--out", str(out_p)]
    print(f"[vLLM] {label} | kv_cache_dtype={spec.get('kv_cache_dtype', 'auto')} ...", flush=True)
    # own process group: vLLM starts child processes, and all of them must go to free the GPU
    with open(d / "full.log", "w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout)
        except subprocess.TimeoutExpired:
            code = f"timeout after {timeout}s"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
    text = (d / "full.log").read_text(errors="replace")
    log = [l.strip() for l in text.splitlines() if any(k in l for k in LOG_KEYS)][:200]
    if code != 0 or not out_p.exists():
        tail = "\n".join(text.splitlines()[-25:])
        return {"error": f"exit {code}", "log_tail": tail, "log": log, "full_log": str(d / "full.log")}
    res = json.loads(out_p.read_text())
    res["log"] = log
    res["full_log"] = str(d / "full.log")
    if show:
        seen = set()
        for l in log:
            short = l.split("] ", 1)[-1][:170]
            if short not in seen and any(k in short for k in ("Selected", "Using", "Marlin", "emulat", "KV cache",
                                                                "Model loading took")):
                seen.add(short)
                print("    ", short)
    return res


def kernel_flags(log_lines):
    """Simple flags: did this run fall back to weight-only / emulated kernels?"""
    joined = "\n".join(log_lines)
    return {"marlin_fallback": "Marlin" in joined or "marlin" in joined,
            "emulation": "emulat" in joined}
