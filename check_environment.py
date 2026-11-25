"""
check_environment.py
TerraVision AI - Environment Verification Script

This script checks and displays:
1. Python version and Operating System
2. PyTorch installation and version
3. CUDA and NVIDIA GPU availability
4. GPU name and memory details
5. Versions of required computer vision and machine learning libraries
"""

import sys
import platform

print("=" * 60)
print("     TerraVision AI - Environment Verification")
print("=" * 60)

# 1. Python and Operating System
print("\n[1] System Information:")
print(f"  - Python Version : {platform.python_version()} ({platform.architecture()[0]})")
print(f"  - Python Path    : {sys.executable}")
print(f"  - OS / Platform  : {platform.system()} {platform.release()} ({platform.version()})")

# 2. PyTorch and CUDA Status
print("\n[2] PyTorch & CUDA Information:")
try:
    import torch
    print(f"  - PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"  - CUDA Available : {cuda_available}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        device_id = 0
        device_name = torch.cuda.get_device_name(device_id)
        cuda_version = torch.version.cuda
        total_memory_gb = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
        
        print(f"  - CUDA Version   : {cuda_version}")
        print(f"  - GPU Devices    : {device_count}")
        print(f"  - GPU 0 Name     : {device_name}")
        print(f"  - GPU 0 Memory   : {total_memory_gb:.2f} GB")
    else:
        print("  - Notice         : CUDA is not available. PyTorch will run on CPU.")
except ImportError:
    print("  - PyTorch is NOT installed!")

# 3. Installed Core Libraries
print("\n[3] Library Versions:")
libraries_to_check = [
    ("TorchVision", "torchvision"),
    ("NumPy", "numpy"),
    ("Pillow (PIL)", "PIL"),
    ("OpenCV", "cv2"),
    ("Matplotlib", "matplotlib"),
    ("tqdm", "tqdm"),
    ("Scikit-Image", "skimage"),
    ("Streamlit", "streamlit"),
]

for display_name, module_name in libraries_to_check:
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", "Installed (no __version__)")
        print(f"  - {display_name:<16} : {version}")
    except ImportError:
        print(f"  - {display_name:<16} : NOT INSTALLED")

print("\n" + "=" * 60)
print("Environment check finished.")
print("=" * 60)
