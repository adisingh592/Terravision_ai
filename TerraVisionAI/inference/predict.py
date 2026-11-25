"""
predict.py
TerraVision AI - Schematic-to-Satellite Image Inference

Supports:
1. Single Image Inference: Translates one schematic map image to a satellite-style image.
2. Folder Batch Inference: Translates all supported images inside an input folder with live
   tqdm progress reporting and completion counters.

Requirements satisfied:
- Loads trained U-Net Generator ONLY (Discriminator is not required for inference).
- Supports CUDA GPU with automatic CPU fallback.
- Applies exact [-1.0, 1.0] normalization and [0.0, 1.0] denormalization.
- Preserves original input files untouched.
"""

import os
import sys
import argparse
from PIL import Image
import torch
import torchvision.transforms.functional as TF

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import INPUT_CHANNELS, OUTPUT_CHANNELS, IMAGE_SIZE, NGF, get_device
from models.generator import build_generator
from training.monitor import configure_console_encoding, log_status, make_progress_bar

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
DEFAULT_CHECKPOINT = os.path.join(
    PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth"
)


def load_generator_for_inference(checkpoint_path, device):
    """Loads trained Generator weights onto the target device."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Generator checkpoint not found: {checkpoint_path}")

    log_status("INFERENCE", f"Loading Generator checkpoint: {checkpoint_path}")
    generator = build_generator(
        in_channels=INPUT_CHANNELS,
        out_channels=OUTPUT_CHANNELS,
        ngf=NGF,
        device=device,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "generator_state_dict" in checkpoint:
        generator.load_state_dict(checkpoint["generator_state_dict"])
        epoch = checkpoint.get("epoch", "unknown")
        val_l1 = checkpoint.get("val_loss_l1", None)
        info = f"Epoch {epoch}" + (f", Val L1: {val_l1:.4f}" if isinstance(val_l1, (int, float)) else "")
        log_status("CHECK", f"Generator loaded ({info})")
    else:
        generator.load_state_dict(checkpoint)
        log_status("CHECK", "Generator state dict loaded")

    generator.eval()
    return generator


def preprocess_map_image(image_path, img_size=IMAGE_SIZE):
    """Loads an RGB schematic map image, resizes to img_size, and normalizes to [-1, 1]."""
    with Image.open(image_path) as img:
        orig_size = img.size
        rgb = img.convert("RGB")
        resized = TF.resize(rgb, (img_size, img_size), interpolation=TF.InterpolationMode.BICUBIC)
        tensor = TF.to_tensor(resized)  # [0.0, 1.0]
        normalized = (tensor - 0.5) / 0.5  # [-1.0, 1.0]
    return normalized.unsqueeze(0), orig_size


def postprocess_tensor_to_pil(tensor, target_size=None):
    """Denormalizes [-1, 1] tensor to [0, 255] PIL RGB image."""
    denorm = torch.clamp((tensor.squeeze(0).cpu() + 1.0) / 2.0, 0.0, 1.0)
    pil_img = TF.to_pil_image(denorm)
    if target_size is not None and pil_img.size != target_size:
        pil_img = pil_img.resize(target_size, Image.Resampling.BICUBIC)
    return pil_img


def predict_single(generator, input_path, output_path, device, img_size=IMAGE_SIZE, preserve_size=False):
    """Generates one satellite-style image from one schematic map image."""
    input_tensor, orig_size = preprocess_map_image(input_path, img_size=img_size)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        fake_sat = generator(input_tensor)

    target_size = orig_size if preserve_size else None
    out_img = postprocess_tensor_to_pil(fake_sat, target_size=target_size)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_img.save(output_path)
    return output_path


def run_inference(
    input_path,
    output_path,
    checkpoint_path=DEFAULT_CHECKPOINT,
    device=None,
    img_size=IMAGE_SIZE,
    preserve_size=False,
):
    """Runs single-image or folder batch inference with live terminal progress."""
    configure_console_encoding()
    if device is None:
        device = get_device()

    print("\n" + "=" * 50)
    print("TERRAVISION AI - IMAGE GENERATION")
    print("=" * 50)

    if not os.path.exists(input_path):
        log_status("ERROR", f"Input path does not exist: {input_path}")
        raise FileNotFoundError(f"Input path not found: {input_path}")

    generator = load_generator_for_inference(checkpoint_path, device)
    device_label = f"CUDA ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "CPU"

    # Single-file mode
    if os.path.isfile(input_path):
        if os.path.isdir(output_path) or not os.path.splitext(output_path)[1]:
            os.makedirs(output_path, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(input_path))[0] + "_generated.png"
            final_out = os.path.join(output_path, base_name)
        else:
            final_out = output_path

        print(f"\nMode   : Single Image")
        print(f"Input  : {input_path}")
        print(f"Device : {device_label}\n", flush=True)

        pbar = make_progress_bar(total=1, desc="Generating", unit="img", leave=True)
        predict_single(generator, input_path, final_out, device, img_size=img_size, preserve_size=preserve_size)
        pbar.update(1)
        pbar.close()

        log_status("COMPLETE", f"Generated image saved -> {final_out}")
        print("=" * 50 + "\n", flush=True)
        return {"completed": 1, "failed": 0, "outputs": [final_out]}

    # Folder batch mode
    files = sorted(
        f for f in os.listdir(input_path)
        if os.path.isfile(os.path.join(input_path, f)) and f.lower().endswith(SUPPORTED_EXTENSIONS)
    )
    total = len(files)
    os.makedirs(output_path, exist_ok=True)

    print(f"\nInput images found : {total}")
    print(f"Input folder       : {input_path}")
    print(f"Output folder      : {output_path}")
    print(f"Device             : {device_label}\n", flush=True)

    if total == 0:
        log_status("WARNING", "No supported image files found in input folder.")
        print("=" * 50 + "\n", flush=True)
        return {"completed": 0, "failed": 0, "outputs": []}

    completed = 0
    failed = 0
    outputs = []

    pbar = make_progress_bar(total=total, desc="Processing", unit="img", leave=True)
    for fname in files:
        in_file = os.path.join(input_path, fname)
        out_name = os.path.splitext(fname)[0] + "_generated.png"
        out_file = os.path.join(output_path, out_name)
        try:
            predict_single(generator, in_file, out_file, device, img_size=img_size, preserve_size=preserve_size)
            completed += 1
            outputs.append(out_file)
        except Exception as e:
            failed += 1
            log_status("ERROR", f"Failed on {fname}: {e}")
        pbar.update(1)
        pbar.set_postfix({"ok": completed, "err": failed})
    pbar.close()

    remaining = total - completed - failed
    print(f"\nCompleted : {completed}")
    print(f"Failed    : {failed}")
    print(f"Remaining : {remaining}")
    print("=" * 50 + "\n", flush=True)
    log_status("COMPLETE", f"Batch inference finished ({completed}/{total} succeeded)")
    return {"completed": completed, "failed": failed, "outputs": outputs}


def parse_args():
    parser = argparse.ArgumentParser(description="TerraVision AI - Pix2Pix Inference")
    parser.add_argument("--input", "-i", required=True, help="Input schematic image file or folder")
    parser.add_argument("--output", "-o", required=True, help="Output image path or folder")
    parser.add_argument("--checkpoint", "-c", default=DEFAULT_CHECKPOINT, help="Path to Generator checkpoint")
    parser.add_argument("--img-size", type=int, default=IMAGE_SIZE, help="Model input/output square size")
    parser.add_argument("--preserve-size", action="store_true", help="Resize generated output back to input dimensions")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dev = torch.device(args.device) if args.device else get_device()
    run_inference(
        input_path=args.input,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        device=dev,
        img_size=args.img_size,
        preserve_size=args.preserve_size,
    )
