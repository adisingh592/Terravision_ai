"""
api.py
TerraVision AI - Starlette/Uvicorn REST API Wrapper

Exposes the existing PyTorch Pix2Pix inference pipeline, model loader,
image validator, and SQLite generation history database over HTTP for the
React frontend, without duplicating model architecture or inference logic.
"""

import os
import sys
from contextlib import asynccontextmanager
import torch
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.database import (
    DEFAULT_DB_PATH,
    clear_history,
    delete_generation_record,
    get_generation_count,
    list_generations,
)
from app.utils.generation import DEFAULT_APP_OUTPUT_DIR, run_single_generation
from app.utils.image_processing import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    image_to_download_bytes,
)
from app.utils.model_loader import get_generator
from PIL import Image


def _short_gpu_name(device_label):
    if "RTX 3050" in device_label:
        return "RTX 3050"
    if "(" in device_label and ")" in device_label:
        inner = device_label.split("(", 1)[1].rsplit(")", 1)[0]
        return inner.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
    return device_label


def _serialize_record(record):
    rid = record["id"]
    orig_exists = os.path.isfile(record["original_path"])
    gen_exists = os.path.isfile(record["generated_path"])
    return {
        **record,
        "files_exist": orig_exists and gen_exists,
        "original_url": f"/api/history/{rid}/original",
        "generated_url": f"/api/history/{rid}/generated",
        "download_url": f"/api/history/{rid}/download",
    }


def _find_record_by_id(record_id):
    records = list_generations(limit=500, db_path=DEFAULT_DB_PATH)
    return next((r for r in records if r["id"] == record_id), None)


async def health_endpoint(request):
    return JSONResponse({"status": "ok", "service": "TerraVision AI API"})


async def model_info_endpoint(request):
    device_choice = request.query_params.get("device", "Auto")
    try:
        bundle = await run_in_threadpool(get_generator, None, device_choice)
        return JSONResponse(
            {
                "status": "ready",
                "model": "Pix2Pix",
                "architecture": "U-Net Generator + 70x70 PatchGAN Discriminator",
                "task": "Schematic-to-Satellite-Style Image Translation",
                "resolution": "256 x 256",
                "checkpoint_name": bundle["checkpoint_name"],
                "checkpoint_path": bundle["checkpoint_path"],
                "epoch": bundle["epoch"],
                "val_loss_l1": round(float(bundle["val_loss_l1"]), 4)
                if isinstance(bundle["val_loss_l1"], (int, float))
                else None,
                "device_label": bundle["device_label"],
                "gpu_short": _short_gpu_name(bundle["device_label"]),
                "cuda_available": torch.cuda.is_available(),
                "cuda_active": bundle["cuda_active"],
                "warning": bundle.get("warning"),
                "max_file_size_mb": int(MAX_FILE_SIZE_BYTES / (1024 * 1024)),
                "allowed_formats": sorted(ext.lstrip(".").upper() for ext in ALLOWED_EXTENSIONS),
                "history_count": get_generation_count(DEFAULT_DB_PATH),
            }
        )
    except Exception as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, status_code=500)


async def generate_endpoint(request):
    try:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"detail": "No image file provided."}, status_code=400)

        file_bytes = await upload.read()
        filename = getattr(upload, "filename", None) or "schematic_map.png"
        device_choice = str(form.get("device", "Auto"))
        output_format = str(form.get("output_format", "PNG"))

        result = await run_in_threadpool(
            run_single_generation,
            file_bytes=file_bytes,
            filename=filename,
            device_choice=device_choice,
            output_format=output_format,
            output_dir=DEFAULT_APP_OUTPUT_DIR,
        )

        rid = result["record_id"]
        return JSONResponse(
            {
                "id": rid,
                "record_id": rid,
                "original_filename": result["original_filename"],
                "input_width": result["input_meta"]["width"],
                "input_height": result["input_meta"]["height"],
                "output_width": result["output_size"][0],
                "output_height": result["output_size"][1],
                "output_format": result["output_format"],
                "duration_sec": round(result["duration_sec"], 3),
                "device_used": result["device_used"],
                "epoch": result["epoch"],
                "checkpoint_name": os.path.basename(result["checkpoint_path"]),
                "original_url": f"/api/history/{rid}/original",
                "generated_url": f"/api/history/{rid}/generated",
                "download_url": f"/api/history/{rid}/download",
            }
        )
    except ValueError as val_err:
        return JSONResponse({"detail": str(val_err)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=500)


async def history_list_endpoint(request):
    try:
        limit = int(request.query_params.get("limit", "100"))
        records = await run_in_threadpool(list_generations, limit, DEFAULT_DB_PATH)
        return JSONResponse({"items": [_serialize_record(r) for r in records]})
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=500)


async def history_delete_one_endpoint(request):
    try:
        record_id = int(request.path_params["record_id"])
        await run_in_threadpool(delete_generation_record, record_id, DEFAULT_DB_PATH)
        return JSONResponse({"deleted": record_id})
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=500)


async def history_clear_endpoint(request):
    try:
        await run_in_threadpool(clear_history, DEFAULT_DB_PATH)
        return JSONResponse({"cleared": True})
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=500)


async def history_image_endpoint(request):
    record_id = int(request.path_params["record_id"])
    kind = request.path_params["kind"]
    record = await run_in_threadpool(_find_record_by_id, record_id)
    if record is None:
        return JSONResponse({"detail": "Record not found."}, status_code=404)

    file_path = record["original_path"] if kind == "original" else record["generated_path"]
    if not os.path.isfile(file_path):
        return JSONResponse({"detail": "Image file not found on disk."}, status_code=404)

    return FileResponse(file_path)


async def history_download_endpoint(request):
    record_id = int(request.path_params["record_id"])
    fmt_param = request.query_params.get("format", "PNG").upper()
    record = await run_in_threadpool(_find_record_by_id, record_id)
    if record is None:
        return JSONResponse({"detail": "Record not found."}, status_code=404)

    gen_path = record["generated_path"]
    if not os.path.isfile(gen_path):
        return JSONResponse({"detail": "Generated image not found on disk."}, status_code=404)

    with Image.open(gen_path) as im:
        data, fmt = image_to_download_bytes(im.convert("RGB"), fmt_param)

    stem = os.path.splitext(os.path.basename(record["original_filename"]))[0]
    ext = "jpg" if fmt == "JPEG" else "png"
    media_type = "image/jpeg" if fmt == "JPEG" else "image/png"
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{stem}_satellite.{ext}"'},
    )


async def samples_list_endpoint(request):
    test_maps_dir = os.path.join(PROJECT_ROOT, "dataset", "test", "maps")
    if not os.path.isdir(test_maps_dir):
        return JSONResponse({"items": []})
    files = sorted(f for f in os.listdir(test_maps_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return JSONResponse({"items": [{"filename": f, "url": f"/api/samples/{f}"} for f in files]})


async def sample_file_endpoint(request):
    filename = os.path.basename(request.path_params["filename"])
    file_path = os.path.join(PROJECT_ROOT, "dataset", "test", "maps", filename)
    if not os.path.isfile(file_path):
        return JSONResponse({"detail": "Sample not found."}, status_code=404)
    return FileResponse(file_path)


@asynccontextmanager
async def lifespan(app):
    # Preload cached Generator on startup so first user request is instant
    try:
        await run_in_threadpool(get_generator, None, "Auto")
    except Exception as exc:
        print(f"[WARNING] Startup model preload skipped: {exc}", flush=True)
    yield


FRONTEND_DIST_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")

routes = [
    Route("/api/health", health_endpoint, methods=["GET"]),
    Route("/api/model", model_info_endpoint, methods=["GET"]),
    Route("/api/generate", generate_endpoint, methods=["POST"]),
    Route("/api/history", history_list_endpoint, methods=["GET"]),
    Route("/api/history", history_clear_endpoint, methods=["DELETE"]),
    Route("/api/history/{record_id:int}", history_delete_one_endpoint, methods=["DELETE"]),
    Route("/api/history/{record_id:int}/download", history_download_endpoint, methods=["GET"]),
    Route("/api/history/{record_id:int}/{kind:str}", history_image_endpoint, methods=["GET"]),
    Route("/api/samples", samples_list_endpoint, methods=["GET"]),
    Route("/api/samples/{filename:str}", sample_file_endpoint, methods=["GET"]),
]

if os.path.isdir(FRONTEND_DIST_DIR):
    routes.append(Mount("/", app=StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="frontend"))

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000", "http://127.0.0.1:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(debug=False, routes=routes, middleware=middleware, lifespan=lifespan)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=False)
