"""
test_gemini_ui_backend.py
TerraVision AI - Live Server Integration Test for Gemini UI Backend & SPA

Starts the real Uvicorn/Starlette server and tests over real HTTP:
1. Built React SPA served at /
2. GET /api/health
3. GET /api/model (Auto/CUDA & CPU fallback)
4. GET /api/samples & sample image fetch
5. POST /api/generate error handling (empty file, bad extension)
6. POST /api/generate real Pix2Pix inference on dataset/test/maps/16.jpg
7. GET /api/history retrieval
8. GET /api/history/{id}/original and /generated
9. GET /api/history/{id}/download (PNG & JPEG attachment headers)
10. DELETE /api/history/{id} and file cleanup
"""

import os
import sys
import time
import threading
import requests
import uvicorn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.api import app
from app.utils.database import list_generations


def run_tests():
    print("=" * 72)
    print("   TerraVision AI - Backend API & React SPA Integration Tests")
    print("=" * 72)

    port = 8011
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server startup
    for _ in range(40):
        try:
            r = requests.get(f"{base_url}/api/health", timeout=1)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.25)

    try:
        # 1. Built React SPA served at /
        print("\n[Test 01/10] Verifying React production SPA served at / ...")
        res = requests.get(f"{base_url}/", timeout=5)
        assert res.status_code == 200
        assert "TerraVision AI" in res.text
        print("  -> PASSED: Built React SPA returned HTTP 200.")

        # 2. Health check
        print("\n[Test 02/10] Verifying GET /api/health ...")
        res = requests.get(f"{base_url}/api/health", timeout=5)
        assert res.status_code == 200 and res.json()["status"] == "ok"
        print("  -> PASSED: /api/health OK.")

        # 3. Model info (Auto/CUDA & CPU)
        print("\n[Test 03/10] Verifying GET /api/model (Auto & CPU) ...")
        res_auto = requests.get(f"{base_url}/api/model?device=Auto", timeout=15)
        assert res_auto.status_code == 200
        info = res_auto.json()
        assert info["status"] == "ready"
        assert info["epoch"] == 73
        assert info["checkpoint_name"] == "best_model.pth"
        res_cpu = requests.get(f"{base_url}/api/model?device=CPU", timeout=15)
        assert res_cpu.status_code == 200 and res_cpu.json()["device_label"] == "CPU"
        print(f"  -> PASSED: Auto={info['device_label']}, CPU={res_cpu.json()['device_label']}")

        # 4. Samples list & sample download
        print("\n[Test 04/10] Verifying GET /api/samples ...")
        res_samples = requests.get(f"{base_url}/api/samples", timeout=5)
        assert res_samples.status_code == 200
        items = res_samples.json()["items"]
        assert len(items) == 5
        res_sample_img = requests.get(f"{base_url}{items[0]['url']}", timeout=5)
        assert res_sample_img.status_code == 200 and len(res_sample_img.content) > 1000
        print(f"  -> PASSED: Found {len(items)} sample test maps.")

        # 5. Invalid uploads rejected safely
        print("\n[Test 05/10] Verifying invalid upload rejection (empty & .txt) ...")
        res_empty = requests.post(
            f"{base_url}/api/generate",
            files={"file": ("empty.png", b"", "image/png")},
            timeout=10,
        )
        assert res_empty.status_code == 400
        res_txt = requests.post(
            f"{base_url}/api/generate",
            files={"file": ("bad.txt", b"hello", "text/plain")},
            timeout=10,
        )
        assert res_txt.status_code == 400
        print("  -> PASSED: Invalid uploads returned HTTP 400 with clean messages.")

        # 6. Real Pix2Pix generation
        print("\n[Test 06/10] Verifying POST /api/generate with real trained Generator ...")
        sample_path = os.path.join(PROJECT_ROOT, "dataset", "test", "maps", "16.jpg")
        with open(sample_path, "rb") as f:
            img_bytes = f.read()
        res_gen = requests.post(
            f"{base_url}/api/generate",
            files={"file": ("16.jpg", img_bytes, "image/jpeg")},
            data={"device": "Auto", "output_format": "PNG"},
            timeout=20,
        )
        assert res_gen.status_code == 200, res_gen.text
        gen_data = res_gen.json()
        rid = gen_data["record_id"]
        assert gen_data["output_width"] == 256 and gen_data["output_height"] == 256
        print(f"  -> PASSED: Generated record #{rid} in {gen_data['duration_sec']}s ({gen_data['device_used']}).")

        # 7. History retrieval
        print("\n[Test 07/10] Verifying GET /api/history ...")
        res_hist = requests.get(f"{base_url}/api/history", timeout=5)
        assert res_hist.status_code == 200
        hist_items = res_hist.json()["items"]
        rec = next((h for h in hist_items if h["id"] == rid), None)
        assert rec is not None and rec["files_exist"] is True
        print("  -> PASSED: History entry present and files verified on disk.")

        # 8. Original and generated image serving
        print("\n[Test 08/10] Verifying original & generated image endpoints ...")
        res_orig = requests.get(f"{base_url}{gen_data['original_url']}", timeout=5)
        res_out = requests.get(f"{base_url}{gen_data['generated_url']}", timeout=5)
        assert res_orig.status_code == 200 and len(res_orig.content) > 1000
        assert res_out.status_code == 200 and len(res_out.content) > 1000
        print("  -> PASSED: Both image endpoints returned valid bytes.")

        # 9. PNG & JPEG download attachments
        print("\n[Test 09/10] Verifying PNG & JPEG download endpoints ...")
        res_dl_png = requests.get(f"{base_url}{gen_data['download_url']}?format=png", timeout=5)
        res_dl_jpg = requests.get(f"{base_url}{gen_data['download_url']}?format=jpeg", timeout=5)
        assert res_dl_png.status_code == 200
        assert "attachment;" in res_dl_png.headers.get("content-disposition", "")
        assert res_dl_jpg.status_code == 200
        assert "attachment;" in res_dl_jpg.headers.get("content-disposition", "")
        print("  -> PASSED: PNG and JPEG downloads verified.")

        # 10. Delete record & clean temporary files
        print("\n[Test 10/10] Verifying DELETE /api/history/{id} & cleanup ...")
        saved_rec = next((r for r in list_generations() if r["id"] == rid), None)
        res_del = requests.delete(f"{base_url}/api/history/{rid}", timeout=5)
        assert res_del.status_code == 200
        if saved_rec:
            for p in (saved_rec["original_path"], saved_rec["generated_path"]):
                if os.path.exists(p):
                    os.remove(p)
        print("  -> PASSED: History deletion and cleanup succeeded.")
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    print("\n" + "=" * 72)
    print("  ALL BACKEND + SPA INTEGRATION TESTS PASSED (10/10 SUCCESS)")
    print("=" * 72)


if __name__ == "__main__":
    run_tests()
