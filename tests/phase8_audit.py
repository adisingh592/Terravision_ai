"""
phase8_audit.py
TerraVision AI - Phase 8 Step 1 Complete Project Audit

Inspects all project components, checkpoints, datasets, scripts, frontend,
backend, outputs, logs, tests, and documentation, and prints live progress.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_item(label, condition, detail=""):
    status = "OK" if condition else "MISSING"
    dots = "." * max(2, 30 - len(label))
    msg = f"[CHECK] {label} {dots} {status}"
    if detail:
        msg += f" ({detail})"
    print(msg, flush=True)
    return condition


def main():
    print("[PHASE 8] Starting final audit", flush=True)

    # 1. Project structure
    dirs = [
        "frontend", "backend", "app", "dataset", "models", "training",
        "preprocessing", "inference", "evaluation", "checkpoints",
        "experiments", "outputs", "docs", "tests", "logs",
    ]
    missing_dirs = [d for d in dirs if not os.path.isdir(os.path.join(PROJECT_ROOT, d))]
    check_item("Project structure", len(missing_dirs) == 0, f"{len(dirs) - len(missing_dirs)}/{len(dirs)} dirs")

    # 2. Frontend
    fe_ok = (
        os.path.isfile(os.path.join(PROJECT_ROOT, "frontend", "package.json"))
        and os.path.isfile(os.path.join(PROJECT_ROOT, "frontend", "src", "App.tsx"))
        and os.path.isfile(os.path.join(PROJECT_ROOT, "frontend", "dist", "index.html"))
    )
    check_item("Frontend", fe_ok, "React + Vite + TS + Tailwind + dist/")

    # 3. Backend & API
    be_ok = (
        os.path.isfile(os.path.join(PROJECT_ROOT, "backend", "api.py"))
        and os.path.isfile(os.path.join(PROJECT_ROOT, "app", "utils", "generation.py"))
        and os.path.isfile(os.path.join(PROJECT_ROOT, "app", "utils", "database.py"))
    )
    check_item("Backend & API", be_ok, "Starlette/Uvicorn REST API + SQLite")

    # 4. Model & Checkpoints
    base_cp = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth")
    exp01_cp = os.path.join(PROJECT_ROOT, "experiments", "phase7", "experiment_01", "checkpoints", "best_model.pth")
    check_item("Baseline checkpoint", os.path.isfile(base_cp), "Epoch 73")
    check_item("Phase 7 Exp 01 checkpoint", os.path.isfile(exp01_cp), "Epoch 91")

    # 5. Dataset
    tr = len(os.listdir(os.path.join(PROJECT_ROOT, "dataset", "train", "maps")))
    va = len(os.listdir(os.path.join(PROJECT_ROOT, "dataset", "validation", "maps")))
    te = len(os.listdir(os.path.join(PROJECT_ROOT, "dataset", "test", "maps")))
    check_item("Dataset", tr == 40 and va == 5 and te == 5, f"Train={tr}, Val={va}, Test={te}")

    # 6. Training, Inference, Evaluation
    tr_ok = os.path.isfile(os.path.join(PROJECT_ROOT, "training", "train.py"))
    inf_ok = os.path.isfile(os.path.join(PROJECT_ROOT, "inference", "predict.py"))
    ev_ok = os.path.isfile(os.path.join(PROJECT_ROOT, "evaluation", "evaluate.py"))
    check_item("Training pipeline", tr_ok)
    check_item("Inference", inf_ok)
    check_item("Evaluation", ev_ok)

    # 7. Tests
    test_files = [f for f in os.listdir(os.path.join(PROJECT_ROOT, "tests")) if f.endswith(".py")]
    check_item("Tests", len(test_files) >= 7, f"{len(test_files)} test scripts")

    # 8. Documentation & License check
    doc_files = [f for f in os.listdir(os.path.join(PROJECT_ROOT, "docs")) if f.endswith(".md")]
    has_license = os.path.isfile(os.path.join(PROJECT_ROOT, "LICENSE"))
    check_item("Documentation", len(doc_files) >= 7, f"{len(doc_files)} existing docs; LICENSE={has_license}")

    # 9. Cleanup scan
    pycache_dirs = []
    for root, dirnames, _ in os.walk(PROJECT_ROOT):
        if ".venv" in root or "node_modules" in root or ".git" in root:
            continue
        for dn in dirnames:
            if dn == "__pycache__":
                pycache_dirs.append(os.path.relpath(os.path.join(root, dn), PROJECT_ROOT))

    app_uploads = os.listdir(os.path.join(PROJECT_ROOT, "outputs", "app_uploads")) if os.path.isdir(os.path.join(PROJECT_ROOT, "outputs", "app_uploads")) else []
    app_gen = os.listdir(os.path.join(PROJECT_ROOT, "outputs", "generated", "app")) if os.path.isdir(os.path.join(PROJECT_ROOT, "outputs", "generated", "app")) else []
    print(f"[INFO] __pycache__ directories (excl .venv): {len(pycache_dirs)}", flush=True)
    print(f"[INFO] outputs/app_uploads files: {len(app_uploads)} | outputs/generated/app files: {len(app_gen)}", flush=True)
    print("[PHASE 8] Audit completed", flush=True)


if __name__ == "__main__":
    main()
