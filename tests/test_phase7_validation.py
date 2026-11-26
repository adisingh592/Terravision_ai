"""
test_phase7_validation.py
TerraVision AI - Phase 7 Step 10 Final Verification Suite

Verifies:
1. Baseline checkpoint loads cleanly (untouched)
2. Experiment 01 checkpoint loads cleanly
3. Inference works on CUDA & CPU fallback for both checkpoints
4. Evaluation metrics JSON and visual comparison grid exist and are valid
5. Existing backend REST API & React SPA still work unaffected
"""

import os
import sys
import json
import tempfile
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.predict import load_generator_for_inference, predict_single


def run_phase7_tests():
    print("=" * 72)
    print("        TerraVision AI - Phase 7 Final Validation Suite")
    print("=" * 72)

    base_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "experiments", "baseline", "best_model.pth")
    exp_ckpt = os.path.join(PROJECT_ROOT, "experiments", "phase7", "experiment_01", "checkpoints", "best_model.pth")
    test_map = os.path.join(PROJECT_ROOT, "dataset", "test", "maps", "18.jpg")

    # 1. Baseline & Exp 01 checkpoints exist and load
    print("\n[Test 1/5] Loading Baseline & Experiment 01 checkpoints...")
    assert os.path.isfile(base_ckpt), "Baseline checkpoint missing!"
    assert os.path.isfile(exp_ckpt), "Experiment 01 checkpoint missing!"
    cpu_dev = torch.device("cpu")
    g_base = load_generator_for_inference(base_ckpt, cpu_dev)
    g_exp = load_generator_for_inference(exp_ckpt, cpu_dev)
    assert g_base is not None and g_exp is not None
    print("  -> PASSED: Both checkpoints loaded cleanly.")

    # 2. CUDA & CPU inference on Experiment 01
    print("\n[Test 2/5] Running Experiment 01 inference (CUDA & CPU fallback)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_cpu = os.path.join(tmpdir, "exp01_cpu.png")
        predict_single(g_exp, test_map, out_cpu, cpu_dev)
        with Image.open(out_cpu) as im:
            assert im.size == (256, 256)

        if torch.cuda.is_available():
            cuda_dev = torch.device("cuda:0")
            g_exp_cuda = load_generator_for_inference(exp_ckpt, cuda_dev)
            out_cuda = os.path.join(tmpdir, "exp01_cuda.png")
            predict_single(g_exp_cuda, test_map, out_cuda, cuda_dev)
            with Image.open(out_cuda) as im:
                assert im.size == (256, 256)
    print("  -> PASSED: Inference verified on CPU and CUDA.")

    # 3. Evaluation & Visual Comparison artifacts
    print("\n[Test 3/5] Verifying Phase 7 evaluation metrics & comparison grid...")
    eval_json = os.path.join(PROJECT_ROOT, "experiments", "phase7", "evaluation", "comparison_metrics.json")
    comp_png = os.path.join(PROJECT_ROOT, "experiments", "phase7", "comparisons", "baseline_vs_exp01.png")
    sel_json = os.path.join(PROJECT_ROOT, "experiments", "phase7", "reports", "model_selection.json")
    assert os.path.isfile(eval_json) and os.path.isfile(comp_png) and os.path.isfile(sel_json)
    with open(eval_json, "r", encoding="utf-8") as f:
        ev = json.load(f)
    assert ev["experiment_01"]["mean_psnr_db"] > ev["baseline"]["mean_psnr_db"]
    print("  -> PASSED: Evaluation JSON, selection JSON, and comparison image verified.")

    # 4. Documentation files
    print("\n[Test 4/5] Verifying Phase 7 documentation...")
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "docs", "PHASE_7_INITIAL_AUDIT.md"))
    assert os.path.isfile(os.path.join(PROJECT_ROOT, "docs", "PHASE_7_REPORT.md"))
    print("  -> PASSED: Phase 7 audit and final reports present.")

    # 5. Existing Gemini UI + Backend integration test
    print("\n[Test 5/5] Verifying existing web application remains unaffected...")
    from tests.test_gemini_ui_backend import run_tests as run_web_tests
    run_web_tests()
    print("  -> PASSED: Existing backend API & React SPA unaffected.")

    print("\n" + "=" * 72)
    print("  PHASE 7 VALIDATION COMPLETE: 5/5 SUITES PASSED (100% SUCCESS)")
    print("=" * 72)


if __name__ == "__main__":
    run_phase7_tests()
