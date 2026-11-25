"""
monitor.py
TerraVision AI - Live Terminal Progress & GPU Telemetry Helper

Provides cross-platform terminal status formatting, safe tqdm progress bars
(compatible with VS Code, Antigravity, Windows PowerShell, and CMD), duration
formatting, and honest CUDA / nvidia-smi hardware monitoring.
"""

import sys
import subprocess
import torch
from tqdm import tqdm


def configure_console_encoding():
    """Attempts UTF-8 console output without failing on restricted streams."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def can_encode_unicode_bar():
    """Checks whether stdout can safely render Unicode block characters."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "█░".encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def format_duration(seconds):
    """Formats seconds into HH:MM:SS."""
    if seconds is None or seconds < 0:
        return "00:00:00"
    total_sec = int(round(seconds))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def log_status(tag, message):
    """Prints a standardized terminal status line."""
    print(f"[{tag}] {message}", flush=True)


def get_gpu_utilization():
    """
    Queries real GPU compute utilization via nvidia-smi.
    Returns e.g. '45%' or 'N/A' if unavailable. Never fabricates values.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits"
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True
        )
        val = out.strip().splitlines()[0].strip()
        if val.isdigit():
            return f"{val}%"
    except Exception:
        pass
    return "N/A"


def get_gpu_stats(device=None, query_utilization=False):
    """
    Collects real GPU telemetry for CUDA devices.
    Returns CPU-safe defaults when CUDA is not active.
    """
    is_cuda = torch.cuda.is_available() and (device is None or device.type == "cuda")
    if not is_cuda:
        return {
            "available": False,
            "name": "CPU",
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "total_gb": 0.0,
            "utilization": "N/A"
        }

    idx = device.index if (device is not None and device.index is not None) else 0
    props = torch.cuda.get_device_properties(idx)
    allocated_gb = torch.cuda.memory_allocated(idx) / (1024 ** 3)
    reserved_gb = torch.cuda.memory_reserved(idx) / (1024 ** 3)
    total_gb = props.total_memory / (1024 ** 3)
    util = get_gpu_utilization() if query_utilization else "N/A"

    return {
        "available": True,
        "name": torch.cuda.get_device_name(idx),
        "allocated_gb": allocated_gb,
        "reserved_gb": reserved_gb,
        "total_gb": total_gb,
        "utilization": util
    }


def make_progress_bar(iterable=None, total=None, desc="", unit="it", leave=True):
    """
    Creates an in-place updating tqdm progress bar readable across Windows terminals.
    """
    use_ascii = not can_encode_unicode_bar()
    bar_fmt = "{desc}: |{bar:25}| {percentage:3.0f}% [{n_fmt}/{total_fmt}, {rate_fmt}, ETA {remaining}]{postfix}"
    return tqdm(
        iterable=iterable,
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        ascii=use_ascii,
        dynamic_ncols=True,
        bar_format=bar_fmt,
        file=sys.stdout
    )
