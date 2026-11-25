"""
test_gpu.py
TerraVision AI - GPU Acceleration and Tensor Calculation Test

This script:
1. Checks if CUDA is available.
2. Selects GPU device if available (with graceful fallback to CPU).
3. Creates sample tensors on the selected device.
4. Performs a simple matrix multiplication.
5. Measures execution time.
6. Prints results cleanly and safely handles systems without a GPU.
"""

import time
import torch

print("=" * 60)
print("     TerraVision AI - GPU & Tensor Verification")
print("=" * 60)

# Step 1: Detect available device
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    print(f"CUDA status: ACTIVE")
    print(f"Selected Device : {device_name} ({device})")
    print(f"Total VRAM      : {total_memory:.1f} MB")
else:
    device = torch.device("cpu")
    print("CUDA status: NOT AVAILABLE (Falling back to CPU)")
    print(f"Selected Device : CPU ({device})")

print("-" * 60)

# Step 2: Create tensors on the target device
matrix_size = 1000
print(f"Creating two {matrix_size}x{matrix_size} tensors on {device}...")

tensor_a = torch.rand(matrix_size, matrix_size, device=device)
tensor_b = torch.rand(matrix_size, matrix_size, device=device)

print(f"Tensor A shape: {tensor_a.shape}, device: {tensor_a.device}")
print(f"Tensor B shape: {tensor_b.shape}, device: {tensor_b.device}")

# Step 3: Perform calculation and measure time
print("\nPerforming matrix multiplication (Tensor A @ Tensor B)...")

# If using CUDA, synchronize first for accurate timing
if device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.time()
result = torch.matmul(tensor_a, tensor_b)

if device.type == "cuda":
    torch.cuda.synchronize()

end_time = time.time()
elapsed_ms = (end_time - start_time) * 1000

# Step 4: Display results
print(f"Calculation completed successfully!")
print(f"Result shape    : {result.shape}")
print(f"Result sum      : {result.sum().item():.4f}")
print(f"Execution time  : {elapsed_ms:.2f} ms")

# Step 5: Check memory allocation if on GPU
if device.type == "cuda":
    allocated_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
    print(f"GPU Allocated   : {allocated_mb:.2f} MB")
    print(f"GPU Reserved    : {reserved_mb:.2f} MB")

print("=" * 60)
print("GPU and Tensor test passed successfully.")
print("=" * 60)
