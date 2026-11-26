"""
model_loader.py
TerraVision AI - Cached Pix2Pix Generator Loader & Device Resolver

Reuses inference/predict.py without duplicating the U-Net Generator architecture.
Loads only the Generator (never the Discriminator) and caches it in memory across
Streamlit interactions for fast repeated inference.
"""

import os
import sys
import torch
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.predict import load_generator_for_inference, DEFAULT_CHECKPOINT


def find_best_checkpoint():
    """
    Locates the best trained Generator checkpoint (preferring the Phase 7
    improved model over the baseline) and verifies its existence.
    """
    candidates = [
        os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "gmaps_deepglobe_v1", "best_model.pth"),
        os.path.join(PROJECT_ROOT, "experiments", "phase7", "experiment_01", "checkpoints", "best_model.pth"),
        DEFAULT_CHECKPOINT,
        os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "latest_checkpoint.pth"),
        os.path.join(PROJECT_ROOT, "checkpoints", "best_model.pth"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return DEFAULT_CHECKPOINT


def resolve_device(device_choice="Auto"):
    """
    Resolves device selection ('Auto', 'CUDA', 'CPU') into a torch.device
    and a human-readable status label.
    """
    cuda_available = torch.cuda.is_available()
    choice = (device_choice or "Auto").strip().upper()

    if choice == "CPU":
        return torch.device("cpu"), "CPU", cuda_available, None

    if choice == "CUDA":
        if cuda_available:
            name = torch.cuda.get_device_name(0)
            return torch.device("cuda:0"), f"CUDA ({name})", True, None
        return (
            torch.device("cpu"),
            "CPU (CUDA Fallback)",
            False,
            "CUDA was selected, but no CUDA GPU is available. Falling back to CPU.",
        )

    # Auto mode
    if cuda_available:
        name = torch.cuda.get_device_name(0)
        return torch.device("cuda:0"), f"CUDA ({name})", True, None
    return torch.device("cpu"), "CPU", False, None


@st.cache_resource(show_spinner=False)
def _cached_load_generator(checkpoint_path, device_str):
    """
    Cached resource loader so the 54.4M-parameter Generator is loaded once per
    (checkpoint_path, device) combination and kept resident in memory.
    """
    device = torch.device(device_str)
    print(f"[MODEL] Loading Generator from: {checkpoint_path}", flush=True)
    generator = load_generator_for_inference(checkpoint_path, device)

    ckpt_meta = {"epoch": "Unknown", "val_loss_l1": None}
    try:
        raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(raw_ckpt, dict):
            ckpt_meta["epoch"] = raw_ckpt.get("epoch", "Unknown")
            ckpt_meta["val_loss_l1"] = raw_ckpt.get("val_loss_l1", None)
    except Exception:
        pass

    print(
        f"[{'GPU' if device.type == 'cuda' else 'CPU'}] "
        f"{'CUDA' if device.type == 'cuda' else 'CPU'} selected ({device})",
        flush=True,
    )
    return generator, ckpt_meta


def get_generator(checkpoint_path=None, device_choice="Auto"):
    """
    Public interface for obtaining the cached Generator, resolved device, and metadata.
    Raises clear errors if the checkpoint is missing or loading fails.
    """
    ckpt_path = checkpoint_path or find_best_checkpoint()
    if not os.path.isfile(ckpt_path):
        print(f"[ERROR] Trained checkpoint not found at: {ckpt_path}", flush=True)
        raise FileNotFoundError(
            f"Trained model checkpoint not found at '{ckpt_path}'. "
            "Please ensure Phase 5 training completed and best_model.pth exists."
        )

    device, device_label, cuda_active, warning_msg = resolve_device(device_choice)
    try:
        generator, ckpt_meta = _cached_load_generator(ckpt_path, str(device))
    except torch.cuda.OutOfMemoryError as oom_err:
        print(f"[ERROR] CUDA Out-of-Memory while loading Generator: {oom_err}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA Out-of-Memory while loading the Generator. "
            "Switch Device to 'CPU' in Settings or close other GPU applications."
        ) from oom_err
    except Exception as exc:
        print(f"[ERROR] Generator loading failed: {exc}", flush=True)
        raise RuntimeError(f"Failed to load Generator checkpoint: {exc}") from exc

    return {
        "generator": generator,
        "device": device,
        "device_label": device_label,
        "cuda_active": cuda_active,
        "warning": warning_msg,
        "checkpoint_path": ckpt_path,
        "checkpoint_name": os.path.basename(ckpt_path),
        "epoch": ckpt_meta.get("epoch", "Unknown"),
        "val_loss_l1": ckpt_meta.get("val_loss_l1", None),
    }
