# TerraVision AI – Phase 1 Environment Setup & Verification Report

**Project**: TerraVision AI – Schematic-to-Satellite Style Renderer  
**Phase**: Phase 1 – Environment Setup and Configuration  
**Date**: November 24, 2026  
**Status**: Completed and Verified  

---

## 1. Setup Summary

All prerequisites and initial project requirements for Phase 1 have been fully established:
- Project folder structure created and organized.
- Isolated Python virtual environment (`.venv`) initialized and active.
- NVIDIA CUDA 12.8 compatible PyTorch and TorchVision installed and verified.
- Core image processing, visualization, and application libraries installed.
- VS Code workspace configured for the `.venv` Python interpreter.
- Git configuration (`.gitignore`) established to safeguard against committing checkpoints, virtual environments, and datasets.
- Verification scripts created, executed, and passed without errors.

---

## 2. System & Hardware Specifications

| Component | Detected Specification |
| :--- | :--- |
| **Operating System** | Windows 11 (Version 10.0.26300, 64-bit) |
| **Python Version** | Python 3.13.14 (64-bit) |
| **Python Executable** | `G:\genai project\.venv\Scripts\python.exe` |
| **GPU Model** | NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| **Dedicated VRAM** | 6.00 GB (6,143.5 MB) |
| **NVIDIA Driver** | 617.42 |
| **System CUDA Runtime** | CUDA 13.4 driver layer / CUDA 12.8 PyTorch wheel |

---

## 3. Installed Core Libraries & Versions

| Package | Version | Purpose |
| :--- | :--- | :--- |
| **torch** | `2.11.0+cu128` | Deep learning framework with CUDA acceleration |
| **torchvision** | `0.26.0+cu128` | Image transformation & pre-trained vision models |
| **numpy** | `2.5.4` | Numerical array operations and tensor conversions |
| **Pillow (PIL)** | `13.0.0` | Image loading, resizing, format conversions |
| **opencv-python** | `5.1.0.95` | Real-time computer vision, filtering, I/O |
| **matplotlib** | `3.11.2` | Visualization, training loss plots, side-by-side grids |
| **tqdm** | `4.70.1` | Training loop progress bars |
| **scikit-image** | `0.26.0` | Image processing, SSIM & PSNR metric calculation |
| **streamlit** | `1.67.0` | Interactive web dashboard for user interaction |

---

## 4. Verification Scripts and Actual Outputs

All three verification scripts were executed using the virtual environment interpreter (`.venv\Scripts\python.exe`). Below are the actual execution outputs.

### 4.1. General Environment Diagnostics (`check_environment.py`)

```text
============================================================
     TerraVision AI - Environment Verification
============================================================

[1] System Information:
  - Python Version : 3.13.14 (64bit)
  - Python Path    : G:\genai project\.venv\Scripts\python.exe
  - OS / Platform  : Windows 11 (10.0.26300)

[2] PyTorch & CUDA Information:
  - PyTorch Version: 2.11.0+cu128
  - CUDA Available : True
  - CUDA Version   : 12.8
  - GPU Devices    : 1
  - GPU 0 Name     : NVIDIA GeForce RTX 3050 6GB Laptop GPU
  - GPU 0 Memory   : 6.00 GB

[3] Library Versions:
  - TorchVision      : 0.26.0+cu128
  - NumPy            : 2.5.4
  - Pillow (PIL)     : 13.0.0
  - OpenCV           : 5.1.0
  - Matplotlib       : 3.11.2
  - tqdm             : 4.70.1
  - Scikit-Image     : 0.26.0
  - Streamlit        : 1.67.0

============================================================
Environment check finished.
============================================================
```

### 4.2. GPU Acceleration & Tensor Operations (`test_gpu.py`)

```text
============================================================
     TerraVision AI - GPU & Tensor Verification
============================================================
CUDA status: ACTIVE
Selected Device : NVIDIA GeForce RTX 3050 6GB Laptop GPU (cuda:0)
Total VRAM      : 6143.5 MB
------------------------------------------------------------
Creating two 1000x1000 tensors on cuda:0...
Tensor A shape: torch.Size([1000, 1000]), device: cuda:0
Tensor B shape: torch.Size([1000, 1000]), device: cuda:0

Performing matrix multiplication (Tensor A @ Tensor B)...
Calculation completed successfully!
Result shape    : torch.Size([1000, 1000])
Result sum      : 250327552.0000
Execution time  : 83.82 ms
GPU Allocated   : 20.00 MB
GPU Reserved    : 22.00 MB
============================================================
GPU and Tensor test passed successfully.
============================================================
```

### 4.3. Image Processing Libraries (`test_image_libraries.py`)

```text
============================================================
     TerraVision AI - Image Processing Libraries Test
============================================================

[1] Testing NumPy:
  - Created NumPy array with shape: (100, 100, 3), dtype: uint8
  - NumPy is working properly.

[2] Testing Pillow (PIL):
  - Saved test image to 'temp_test_image.png' using Pillow.
  - Opened image size: (100, 100), format: PNG
  - Pillow is working properly.

[3] Testing OpenCV (cv2):
  - OpenCV read image shape: (100, 100, 3)
  - Converted to grayscale shape: (100, 100)
  - OpenCV is working properly.

[4] Testing Matplotlib:
  - Rendered figure canvas successfully using Matplotlib (Agg backend).
  - Matplotlib is working properly.

============================================================
All image processing libraries (NumPy, Pillow, OpenCV, Matplotlib)
are functioning correctly!
============================================================
Temporary file 'temp_test_image.png' cleaned up.
```

---

## 5. Issues Encountered & Solutions

1. **Windows File Lock During Test Cleanup**:
   - *Issue*: During initial execution of `test_image_libraries.py`, Windows raised `PermissionError: [WinError 32]` when attempting `os.remove('temp_test_image.png')` because `Image.open()` had not closed the underlying file handle.
   - *Solution*: Encapsulated `Image.open()` inside a `with Image.open(...) as img:` context manager, ensuring the file descriptor is released immediately after inspection.

2. **CUDA Wheel Compatibility for Python 3.13 on Windows**:
   - *Issue*: Standard `pip install torch` can resolve to CPU-only wheels on Windows or conflict with CUDA versions.
   - *Solution*: Targeted PyTorch's official CUDA wheel index (`https://download.pytorch.org/whl/cu128`), installing `torch==2.11.0+cu128` and `torchvision==0.26.0+cu128`, which matched the system's NVIDIA driver (617.42).

---

## 6. Project Directory Layout

```
G:\genai project\
├── .gitignore
├── README.md
├── requirements.txt
├── check_environment.py
├── test_gpu.py
├── test_image_libraries.py
├── .venv\
├── .vscode\
│   ├── extensions.json
│   └── settings.json
├── docs\
│   └── PHASE_1_REPORT.md
└── TerraVisionAI\
    ├── app\
    ├── checkpoints\
    ├── docs\
    │   └── PHASE_1_REPORT.md
    ├── evaluation\
    ├── inference\
    ├── logs\
    ├── models\
    ├── preprocessing\
    ├── training\
    ├── dataset\
    │   ├── processed\
    │   ├── raw\
    │   ├── test\
    │   ├── train\
    │   └── validation\
    └── outputs\
        ├── comparisons\
        └── generated\
```

---

## 7. Remaining Manual Actions

**None.**  
The environment is fully configured and ready for Phase 2 (Dataset collection, paired image alignment, and preprocessing pipeline).
