from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

RUN_ROOT = Path(__file__).resolve().parent
MIN_FREE_DISK_GB = float(os.environ.get("RL_WB_MIN_FREE_DISK_GB", "7.0"))
MAX_RUN_DIR_GB = float(os.environ.get("RL_WB_MAX_RUN_DIR_GB", "15.0"))


def dir_size_gb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total / (1024 ** 3)


def check_disk(run_dir: Path = RUN_ROOT, extra_dir: Path | None = None) -> tuple[bool, dict]:
    usage = shutil.disk_usage("/")
    free_gb = usage.free / (1024 ** 3)
    run_gb = dir_size_gb(run_dir)
    extra_gb = dir_size_gb(extra_dir) if extra_dir is not None else 0.0
    total_used_gb = run_gb + extra_gb
    ok = free_gb >= MIN_FREE_DISK_GB and total_used_gb <= MAX_RUN_DIR_GB
    return ok, {
        "free_gb": round(free_gb, 2),
        "run_gb": round(run_gb, 2),
        "extra_gb": round(extra_gb, 2),
        "total_used_gb": round(total_used_gb, 2),
        "min_free_gb": MIN_FREE_DISK_GB,
        "max_used_gb": MAX_RUN_DIR_GB,
    }


def check_gpu(min_free_mib: int = 8000, max_foreign_mib: int = 2000) -> tuple[bool, dict]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        used_mib, free_mib, util = [int(x.strip()) for x in out.split(",")]
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        return False, {"error": str(exc)}

    my_pid = os.getpid()
    foreign = []
    for line in apps.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = int(parts[0])
        name = parts[1]
        mem = int(parts[2]) if parts[2].isdigit() else 0
        if pid != my_pid and mem > 200:
            foreign.append({"pid": pid, "name": name, "used_mib": mem})

    foreign_mib = sum(x["used_mib"] for x in foreign)
    ok = free_mib >= min_free_mib and foreign_mib <= max_foreign_mib
    return ok, {
        "used_mib": used_mib,
        "free_mib": free_mib,
        "util_pct": util,
        "foreign_compute": foreign,
        "foreign_mib": foreign_mib,
    }


def require_resources(min_free_mib: int = 8000, max_foreign_mib: int = 2000, extra_dir: Path | None = None) -> dict:
    disk_ok, disk = check_disk(extra_dir=extra_dir)
    gpu_ok, gpu = check_gpu(min_free_mib=min_free_mib, max_foreign_mib=max_foreign_mib)
    info = {"disk_ok": disk_ok, "disk": disk, "gpu_ok": gpu_ok, "gpu": gpu}
    if not disk_ok:
        raise RuntimeError(f"disk guard triggered: {disk}")
    if not gpu_ok:
        raise RuntimeError(f"gpu guard triggered: {gpu}")
    return info
