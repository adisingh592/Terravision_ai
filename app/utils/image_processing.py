"""
image_processing.py
TerraVision AI - Image Upload Validation, Storage & Export Utilities

Handles:
- Strict validation of uploaded images (format, empty file, corrupted bytes, oversized dimensions)
- Saving untouched original upload files to disk for reproducible history tracking
- Encoding images to PNG/JPEG download byte buffers and base64 strings
"""

import os
import io
import re
import base64
from datetime import datetime
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB limit
MAX_IMAGE_DIMENSION = 8192              # 8192 px max width or height
MIN_IMAGE_DIMENSION = 32                # 32 px min width or height

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_UPLOAD_DIR = os.path.join(PROJECT_ROOT, "outputs", "app_uploads")


def sanitize_filename(filename):
    """Sanitizes user-supplied filename for safe disk storage."""
    base = os.path.basename(filename or "uploaded_map.png")
    stem, ext = os.path.splitext(base)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "schematic_map"
    return f"{safe_stem}{ext.lower()}"


def format_file_size(num_bytes):
    """Formats bytes into KB or MB."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def validate_uploaded_image(file_bytes, filename):
    """
    Validates raw uploaded image bytes and returns (pil_image_rgb, metadata_dict).
    Raises ValueError with a user-friendly message if invalid.
    """
    if not file_bytes or len(file_bytes) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"Uploaded file '{filename}' ({format_file_size(len(file_bytes))}) exceeds "
            f"the maximum allowed size of {format_file_size(MAX_FILE_SIZE_BYTES)}."
        )

    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext or 'none'}'. "
            f"Supported formats: PNG, JPG, JPEG, WebP."
        )

    # Verify structural integrity without leaving open handles
    try:
        with Image.open(io.BytesIO(file_bytes)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            orig_format = img.format or ext.lstrip(".").upper()
            orig_mode = img.mode
            width, height = img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image dimensions ({width}x{height}) are too small. "
                    f"Minimum allowed size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} px."
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image dimensions ({width}x{height}) exceed the maximum "
                    f"supported size of {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} px."
                )
            rgb_img = img.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Exception) as exc:
        raise ValueError(
            f"File '{filename}' appears corrupted or is not a valid image ({exc})."
        ) from exc

    metadata = {
        "filename": filename,
        "size_bytes": len(file_bytes),
        "size_human": format_file_size(len(file_bytes)),
        "width": width,
        "height": height,
        "format": orig_format,
        "mode": orig_mode,
    }
    return rgb_img, metadata


def save_uploaded_source_file(file_bytes, filename, upload_dir=DEFAULT_UPLOAD_DIR):
    """
    Saves the exact untouched uploaded image bytes to disk and returns the saved path.
    """
    os.makedirs(upload_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = sanitize_filename(filename)
    dest_path = os.path.join(upload_dir, f"{stamp}_{safe_name}")
    with open(dest_path, "wb") as f:
        f.write(file_bytes)
    return dest_path


def image_to_download_bytes(pil_img, output_format="PNG"):
    """Converts a PIL RGB image into downloadable PNG or JPEG bytes."""
    fmt = (output_format or "PNG").upper()
    if fmt in ("JPG", "JPEG"):
        fmt = "JPEG"
    else:
        fmt = "PNG"

    buf = io.BytesIO()
    if fmt == "JPEG":
        pil_img.convert("RGB").save(buf, format="JPEG", quality=95)
    else:
        pil_img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue(), fmt


def image_to_base64_data_uri(pil_img, max_display_px=512):
    """Encodes a PIL image into a base64 PNG data URI for HTML slider comparison."""
    img_copy = pil_img.convert("RGB")
    if max_display_px and (img_copy.width != max_display_px or img_copy.height != max_display_px):
        img_copy = img_copy.resize((max_display_px, max_display_px), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img_copy.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
