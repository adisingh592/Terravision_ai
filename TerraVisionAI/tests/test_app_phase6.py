"""
test_app_phase6.py
TerraVision AI - Phase 6 Web Application Verification Suite

Tests:
1. Checkpoint discovery & Generator-only loading (CUDA & CPU fallback)
2. Missing checkpoint error handling
3. Image upload validation (PNG, JPEG, WebP, empty, corrupted, bad ext, oversized, tiny)
4. Single-image generation pipeline (CUDA & CPU) + output file & download bytes
5. Sequential multi-image generation
6. SQLite generation history CRUD (insert, list, count, delete, clear)
7. Streamlit AppTest rendering of app/main.py
"""

import os
import sys
import io
import tempfile
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.model_loader import find_best_checkpoint, get_generator, resolve_device
from app.utils.image_processing import (
    validate_uploaded_image,
    image_to_download_bytes,
    image_to_base64_data_uri,
)
from app.utils.database import (
    list_generations,
    get_generation_count,
    delete_generation_record,
    clear_history,
)
from app.utils.generation import run_single_generation


def make_image_bytes(fmt="PNG", size=(300, 300), color=(240, 235, 210)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def run_phase6_tests():
    print("=" * 72)
    print("        TerraVision AI - Phase 6 Application Test Suite")
    print("=" * 72)
    passed = 0
    total = 12

    # 1. Checkpoint discovery
    print("\n[Test 01/12] Locating trained baseline checkpoint...")
    ckpt = find_best_checkpoint()
    assert os.path.isfile(ckpt), f"Checkpoint not found: {ckpt}"
    print(f"  -> PASSED: Found {ckpt}")
    passed += 1

    # 2. CUDA & CPU Generator loading
    print("\n[Test 02/12] Loading Generator on Auto/CUDA and CPU fallback...")
    auto_bundle = get_generator(ckpt, device_choice="Auto")
    assert auto_bundle["generator"] is not None
    assert auto_bundle["epoch"] == 73
    cpu_bundle = get_generator(ckpt, device_choice="CPU")
    assert cpu_bundle["device"].type == "cpu"
    print(f"  -> PASSED: Auto={auto_bundle['device_label']}, CPU={cpu_bundle['device_label']}")
    passed += 1

    # 3. Missing checkpoint error handling
    print("\n[Test 03/12] Verifying missing checkpoint error handling...")
    try:
        get_generator(checkpoint_path="checkpoints/nonexistent_model.pth", device_choice="CPU")
        raise AssertionError("Expected FileNotFoundError for missing checkpoint!")
    except FileNotFoundError:
        print("  -> PASSED: FileNotFoundError raised cleanly for missing checkpoint.")
        passed += 1

    # 4. Valid image format uploads (PNG, JPEG, WebP)
    print("\n[Test 04/12] Validating PNG, JPEG, and WebP uploads...")
    for ext, fmt in [("sample.png", "PNG"), ("sample.jpg", "JPEG"), ("sample.webp", "WEBP")]:
        raw = make_image_bytes(fmt=fmt, size=(256, 256))
        rgb, meta = validate_uploaded_image(raw, ext)
        assert rgb.mode == "RGB" and rgb.size == (256, 256)
        assert meta["width"] == 256 and meta["height"] == 256
    print("  -> PASSED: PNG, JPEG, and WebP accepted and validated.")
    passed += 1

    # 5. Invalid, empty, corrupted, and oversized image rejection
    print("\n[Test 05/12] Rejecting empty, bad extension, corrupted, tiny, and oversized images...")
    bad_cases = [
        (b"", "empty.png"),
        (make_image_bytes("PNG"), "not_an_image.txt"),
        (b"not-valid-image-bytes-12345", "corrupted.png"),
        (make_image_bytes("PNG", size=(16, 16)), "tiny.png"),
        (make_image_bytes("PNG", size=(9000, 128)), "too_wide.png"),
    ]
    for b_data, b_name in bad_cases:
        try:
            validate_uploaded_image(b_data, b_name)
            raise AssertionError(f"Expected ValueError for {b_name}!")
        except ValueError:
            pass
    print("  -> PASSED: All 5 invalid upload cases rejected safely without crash.")
    passed += 1

    # 6. Single-image generation (CUDA/Auto) & PNG/JPEG download bytes
    print("\n[Test 06/12] Running real single-image generation + PNG/JPEG downloads...")
    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = os.path.join(tmpdir, "history.db")
        out_dir = os.path.join(tmpdir, "outputs")
        test_map_path = os.path.join(PROJECT_ROOT, "dataset", "test", "maps", "16.jpg")
        with open(test_map_path, "rb") as f:
            real_map_bytes = f.read()

        res = run_single_generation(
            file_bytes=real_map_bytes,
            filename="16.jpg",
            device_choice="Auto",
            output_format="PNG",
            output_dir=out_dir,
            checkpoint_path=ckpt,
            db_path=test_db,
        )
        assert os.path.isfile(res["generated_path"])
        assert os.path.isfile(res["original_path"])
        assert res["output_size"] == (256, 256)
        png_bytes, png_fmt = image_to_download_bytes(res["generated_pil"], "PNG")
        jpg_bytes, jpg_fmt = image_to_download_bytes(res["generated_pil"], "JPEG")
        assert png_fmt == "PNG" and len(png_bytes) > 1000
        assert jpg_fmt == "JPEG" and len(jpg_bytes) > 1000
        # Clean up saved upload file from app_uploads so workspace stays clean
        if os.path.exists(res["original_path"]):
            os.remove(res["original_path"])
        print(f"  -> PASSED: Generated {res['output_size']} in {res['duration_sec']:.2f}s ({res['device_used']})")
        passed += 1

        # 7. CPU fallback generation
        print("\n[Test 07/12] Running single-image generation on CPU fallback...")
        res_cpu = run_single_generation(
            file_bytes=real_map_bytes,
            filename="16_cpu.jpg",
            device_choice="CPU",
            output_format="JPEG",
            output_dir=out_dir,
            checkpoint_path=ckpt,
            db_path=test_db,
        )
        assert "CPU" in res_cpu["device_used"]
        assert res_cpu["output_format"] == "JPEG"
        assert os.path.isfile(res_cpu["generated_path"])
        if os.path.exists(res_cpu["original_path"]):
            os.remove(res_cpu["original_path"])
        print(f"  -> PASSED: CPU fallback generation succeeded in {res_cpu['duration_sec']:.2f}s")
        passed += 1

        # 8. Sequential multi-image batch generation
        print("\n[Test 08/12] Running sequential multi-image batch generation (3 images)...")
        batch_files = ["2.jpg", "8.jpg", "41.jpg"]
        for bf in batch_files:
            p = os.path.join(PROJECT_ROOT, "dataset", "test", "maps", bf)
            with open(p, "rb") as f:
                rb = f.read()
            bres = run_single_generation(
                file_bytes=rb,
                filename=bf,
                device_choice="Auto",
                output_format="PNG",
                output_dir=out_dir,
                checkpoint_path=ckpt,
                db_path=test_db,
            )
            if os.path.exists(bres["original_path"]):
                os.remove(bres["original_path"])
        assert get_generation_count(test_db) == 5
        print("  -> PASSED: Sequential multi-image batch processed cleanly (5 total DB records).")
        passed += 1

        # 9. SQLite History Retrieval, Deletion & Clear
        print("\n[Test 09/12] Verifying SQLite history retrieval, deletion & clear...")
        rows = list_generations(db_path=test_db)
        assert len(rows) == 5
        assert rows[0]["original_filename"] == "41.jpg"
        delete_generation_record(rows[0]["id"], db_path=test_db)
        assert get_generation_count(test_db) == 4
        clear_history(db_path=test_db)
        assert get_generation_count(test_db) == 0
        print("  -> PASSED: SQLite CRUD operations verified.")
        passed += 1

    # 10. Base64 comparison slider encoding
    print("\n[Test 10/12] Verifying base64 data URI generation for comparison slider...")
    uri = image_to_base64_data_uri(Image.new("RGB", (256, 256), (120, 160, 110)), max_display_px=384)
    assert uri.startswith("data:image/png;base64,")
    print("  -> PASSED: Comparison slider image URI generated.")
    passed += 1

    # 11. Device resolution fallback check
    print("\n[Test 11/12] Verifying device resolution logic (Auto/CUDA/CPU)...")
    d_auto, _, _, _ = resolve_device("Auto")
    d_cpu, lbl_cpu, _, _ = resolve_device("CPU")
    assert d_cpu.type == "cpu" and lbl_cpu == "CPU"
    print(f"  -> PASSED: Auto->{d_auto}, CPU->{d_cpu}")
    passed += 1

    # 12. Streamlit AppTest smoke test
    print("\n[Test 12/12] Verifying Streamlit AppTest execution of app/main.py...")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app", "main.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
    print("  -> PASSED: app/main.py rendered cleanly in Streamlit AppTest with 0 exceptions!")
    passed += 1

    print("\n" + "=" * 72)
    print(f"  PHASE 6 TESTS COMPLETE: {passed}/{total} TESTS PASSED (100% SUCCESS)")
    print("=" * 72)


if __name__ == "__main__":
    run_phase6_tests()
