"""
generation.py
TerraVision AI - End-to-End Inference & History Recording Pipeline

Connects uploaded image validation, cached Generator loading, PyTorch
inference_mode execution (reusing inference/predict.py preprocessing &
postprocessing), disk saving, and SQLite history persistence while emitting
live terminal status logs.
"""

import os
import sys
import time
from datetime import datetime
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import IMAGE_SIZE
from inference.predict import preprocess_map_image, postprocess_tensor_to_pil
from app.utils.model_loader import get_generator
from app.utils.image_processing import (
    validate_uploaded_image,
    save_uploaded_source_file,
    sanitize_filename,
)
from app.utils.database import add_generation_record, DEFAULT_DB_PATH

DEFAULT_APP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "generated", "app")


def run_single_generation(
    file_bytes,
    filename,
    device_choice="Auto",
    output_format="PNG",
    output_dir=DEFAULT_APP_OUTPUT_DIR,
    checkpoint_path=None,
    db_path=DEFAULT_DB_PATH,
    status_callback=None,
):
    """
    Executes the full real Pix2Pix Generator inference pipeline on one uploaded map.

    Args:
        file_bytes (bytes): Raw uploaded file bytes.
        filename (str): Uploaded filename.
        device_choice (str): 'Auto', 'CUDA', or 'CPU'.
        output_format (str): 'PNG' or 'JPEG'.
        output_dir (str): Directory to save generated image.
        checkpoint_path (str|None): Optional override checkpoint path.
        db_path (str): SQLite database path.
        status_callback (callable|None): Optional UI callback taking a status string.

    Returns:
        dict with generation metadata, PIL images, paths, and SQLite record ID.
    """
    def notify(ui_msg, terminal_tag, terminal_msg):
        print(f"[{terminal_tag}] {terminal_msg}", flush=True)
        if status_callback is not None:
            status_callback(ui_msg)

    t_start = time.perf_counter()

    # 1. Validate & save untouched source file
    notify("Preparing image...", "UPLOAD", f"Image received: {filename}")
    input_pil, meta = validate_uploaded_image(file_bytes, filename)
    original_path = save_uploaded_source_file(file_bytes, filename)

    # 2. Load cached Generator (no Discriminator)
    notify("Loading model...", "MODEL", "Checking cached Pix2Pix Generator...")
    model_bundle = get_generator(checkpoint_path=checkpoint_path, device_choice=device_choice)
    generator = model_bundle["generator"]
    device = model_bundle["device"]
    print(f"[MODEL] Generator loaded (Epoch {model_bundle['epoch']})", flush=True)
    print(
        f"[{'GPU' if device.type == 'cuda' else 'CPU'}] {model_bundle['device_label']} selected",
        flush=True,
    )

    # 3. Preprocess (resize to 256x256 and normalize to [-1, 1])
    input_tensor, orig_size = preprocess_map_image(original_path, img_size=IMAGE_SIZE)
    print(
        f"[PREPROCESS] Image resized from {orig_size[0]}x{orig_size[1]} to {IMAGE_SIZE}x{IMAGE_SIZE} & normalized",
        flush=True,
    )

    # 4. Run Generator inference with torch.inference_mode()
    notify("Generating satellite-style image...", "INFERENCE", "Generation started")
    try:
        with torch.inference_mode():
            input_gpu = input_tensor.to(device)
            output_tensor = generator(input_gpu)
            generated_pil = postprocess_tensor_to_pil(output_tensor, target_size=None)
            del input_gpu, output_tensor
    except torch.cuda.OutOfMemoryError as oom_err:
        print(f"[ERROR] CUDA Out-of-Memory during inference: {oom_err}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA Out-of-Memory occurred during image generation. "
            "Try switching Device to 'CPU' in Settings or closing GPU applications."
        ) from oom_err
    except Exception as exc:
        print(f"[ERROR] Inference failed: {exc}", flush=True)
        raise RuntimeError(f"Model inference failed: {exc}") from exc

    print("[INFERENCE] Generation completed", flush=True)

    # 5. Save generated image file
    notify("Finalizing output...", "SAVE", f"Saving output to {output_dir}")
    fmt = "JPEG" if (output_format or "PNG").upper() in ("JPG", "JPEG") else "PNG"
    ext = "jpg" if fmt == "JPEG" else "png"

    try:
        os.makedirs(output_dir, exist_ok=True)
        safe_stem = os.path.splitext(sanitize_filename(filename))[0]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_filename = f"{stamp}_{safe_stem}_satellite.{ext}"
        generated_path = os.path.join(output_dir, out_filename)
        if fmt == "JPEG":
            generated_pil.convert("RGB").save(generated_path, format="JPEG", quality=95)
        else:
            generated_pil.convert("RGB").save(generated_path, format="PNG")
    except Exception as exc:
        print(f"[ERROR] Failed to save output image: {exc}", flush=True)
        raise OSError(f"Could not save generated image to '{output_dir}': {exc}") from exc

    print(f"[SAVE] Output saved -> {generated_path}", flush=True)

    duration_sec = time.perf_counter() - t_start

    # 6. Record in SQLite database (paths only, no BLOBs)
    try:
        record_id = add_generation_record(
            original_filename=filename,
            original_path=original_path,
            generated_path=generated_path,
            output_format=fmt,
            input_width=orig_size[0],
            input_height=orig_size[1],
            output_width=generated_pil.width,
            output_height=generated_pil.height,
            duration_sec=duration_sec,
            checkpoint_path=model_bundle["checkpoint_path"],
            device_used=model_bundle["device_label"],
            db_path=db_path,
        )
    except Exception as exc:
        print(f"[ERROR] SQLite history update failed: {exc}", flush=True)
        raise RuntimeError(f"Generated image saved, but history database failed: {exc}") from exc

    print(f"[DATABASE] History updated (Record ID: {record_id})", flush=True)
    print(f"[COMPLETE] Image ready in {duration_sec:.2f}s", flush=True)

    return {
        "record_id": record_id,
        "original_filename": filename,
        "original_path": original_path,
        "generated_path": generated_path,
        "input_pil": input_pil,
        "generated_pil": generated_pil,
        "input_meta": meta,
        "output_size": (generated_pil.width, generated_pil.height),
        "output_format": fmt,
        "duration_sec": duration_sec,
        "device_used": model_bundle["device_label"],
        "checkpoint_path": model_bundle["checkpoint_path"],
        "epoch": model_bundle["epoch"],
    }
