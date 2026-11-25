"""
test_image_libraries.py
TerraVision AI - Image Processing Libraries Test

This script verifies that the core computer vision and image processing
libraries are functioning properly:
1. NumPy: Array creation and manipulation
2. Pillow (PIL): Image creation and saving
3. OpenCV: Image reading and color space conversion
4. Matplotlib: Figure rendering and display test
"""

import os
import numpy as np
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")  # Use headless backend for non-interactive test
import matplotlib.pyplot as plt

print("=" * 60)
print("     TerraVision AI - Image Processing Libraries Test")
print("=" * 60)

temp_image_path = "temp_test_image.png"

try:
    # 1. NumPy Test
    print("\n[1] Testing NumPy:")
    test_array = np.zeros((100, 100, 3), dtype=np.uint8)
    test_array[:, :50] = [255, 0, 0]      # Left half: Red
    test_array[:, 50:] = [0, 255, 0]      # Right half: Green
    print(f"  - Created NumPy array with shape: {test_array.shape}, dtype: {test_array.dtype}")
    print("  - NumPy is working properly.")

    # 2. Pillow Test
    print("\n[2] Testing Pillow (PIL):")
    pil_image = Image.fromarray(test_array)
    pil_image.save(temp_image_path)
    print(f"  - Saved test image to '{temp_image_path}' using Pillow.")
    with Image.open(temp_image_path) as reopened_image:
        print(f"  - Opened image size: {reopened_image.size}, format: {reopened_image.format}")
    print("  - Pillow is working properly.")

    # 3. OpenCV Test
    print("\n[3] Testing OpenCV (cv2):")
    cv_image = cv2.imread(temp_image_path)
    if cv_image is None:
        raise ValueError("OpenCV failed to read the test image.")
    h, w, c = cv_image.shape
    gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    print(f"  - OpenCV read image shape: {cv_image.shape}")
    print(f"  - Converted to grayscale shape: {gray_image.shape}")
    print("  - OpenCV is working properly.")

    # 4. Matplotlib Test
    print("\n[4] Testing Matplotlib:")
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
    ax.set_title("Test Image")
    ax.axis("off")
    fig.canvas.draw()
    plt.close(fig)
    print("  - Rendered figure canvas successfully using Matplotlib (Agg backend).")
    print("  - Matplotlib is working properly.")

    print("\n" + "=" * 60)
    print("All image processing libraries (NumPy, Pillow, OpenCV, Matplotlib)")
    print("are functioning correctly!")
    print("=" * 60)

finally:
    # Clean up temporary test file
    if os.path.exists(temp_image_path):
        os.remove(temp_image_path)
        print(f"Temporary file '{temp_image_path}' cleaned up.")
