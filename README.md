# CCUN: Cascade, Convergent, Unrolled Deep Neural Networks for Blind Image Deconvolution

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview

This repository contains the official implementation of **CCUN (Cascade, Convergent, Unrolled Deep Neural Networks)** for blind image deconvolution. CCUN is a deep learning framework that combines unrolled optimization with neural networks to jointly estimate blur kernels and restore sharp images from blurred observations.


## Architecture

The CCUN framework consists of two main stages:

1. **Kernel Estimation Stage (L iterations)**: Estimates the blur kernel H using learned filters
2. **Image Restoration Stage (T iterations)**: Recovers the sharp image U using the estimated kernel

All operations are performed in the frequency domain for computational efficiency.

## Installation

### Prerequisites

- Python 3.10
- PyTorch 1.8 or higher
- CUDA (optional, for GPU acceleration)

### Dependencies

```bash
pip install torch torchvision
pip install opencv-python
pip install numpy
pip install matplotlib
```

### Clone Repository

```bash
git clone https://github.com/yourusername/CCUN.git
cd CCUN
```


### Testing with trained Model

## Model Download

**Download the pre-trained CCUN model:**

[📥 Download trained Model on BSDS](https://pennstateoffice365-my.sharepoint.com/:f:/g/personal/sxm6547_psu_edu/Emwj3bV0GzNKsnQNr7AjfG0BhGgE5L-yTYFzMCgVjUavCg?e=S8RFdd)

The model file (`CCUN.pth.gz`) contains the trained weights for the CCUN network and unzip it.

### Quick Testing

To test the model quickly, use the provided test script with sample images:

```bash
# Run the test script with sample images from the data folder
python test_model.py
```

The `test_model.py` script will automatically:
- Load the pre-trained model from `CCUN.pth`
- Process sample images from the `data/` folder
- Generate deblurred results and save them
- Compute PSNR and SSIM metrics

**Sample Images**: The `data/` folder contains sample blurred images (`blur_*.png`) and their corresponding ground truth images (`groundtruth_*.png`) for testing.


## File Structure

```
CCUN/
├── network.py              # Main CCUN network implementation
├── operations.py           # Utility functions (PSNR, SSIM, soft thresholding)
├── parameters.py           # Hyperparameter configuration
├── dataloader.py           # Data loading utilities
├── test_model.py           # Testing and evaluation script
├── data/
│   ├── Kernel_Linear.py    # Linear motion blur kernel generation
│   ├── creat_data.py       # Data creation utilities
│   └── *.png               # Sample images
├── CCUN.pth                # Pre-trained model weights
└── README.md
```

## Usage Examples

### Generate Motion Blur Kernels

```python
from data.Kernel_Linear import generate_kernel_dataset

# Generate 1000 linear motion blur kernels
kernel_files = generate_kernel_dataset(
    num_kernels=1000,
    output_dir="linear_kernels",
    target_size=10
)
```

### Evaluate Model Performance

```python
from operations import compute_psnr, compute_ssim

# Compute image quality metrics
psnr_value = compute_psnr(ground_truth, restored_image)
ssim_value = compute_ssim(ground_truth, restored_image)

print(f"PSNR: {psnr_value:.2f} dB")
print(f"SSIM: {ssim_value:.4f}")
```


---

