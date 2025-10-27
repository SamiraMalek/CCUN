#!/usr/bin/env python3
"""
Test script for CCUN model
Loads the trained model and tests it.
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Import project modules
import parameters as pt
import network as net
import operations as op

def load_model(model_path, device):
    """Load the trained CCUN model"""
    print(f"Loading model from {model_path}")
    
    if os.path.exists(model_path):
        # Load the entire model object (saved with torch.save(model, ...))
        model = torch.load(model_path, map_location=device)
        print("Model loaded successfully!")
    else:
        print(f"Warning: Model file {model_path} not found. Creating untrained model.")
        # Initialize delta kernel
        delta_kernel = torch.zeros((pt.batch_size, 1, pt.kernel_size, pt.kernel_size))
        k_start = pt.kernel_size // 2
        delta_kernel[:, :, k_start, k_start] = 1
        
        # Create model
        model = net.CCUN(h_init=delta_kernel, device=device).to(device)
    
    model.eval()  # Set to evaluation mode
    return model

def preprocess_image(image_path, transform):
    """Load and preprocess an image"""
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img)
    return img_tensor

def tensor_to_numpy(tensor):
    """Convert tensor to numpy array for plotting"""
    # Remove batch dimension if present
    if tensor.dim() == 4:
        # Take only the first image from the batch
        tensor = tensor[0]  # This removes the batch dimension
    
    # Convert to numpy
    np_array = tensor.detach().cpu().numpy()
    
    # Debug: print tensor shape
    print(f"Tensor shape: {tensor.shape}, Numpy array shape: {np_array.shape}")
    
    # Handle different tensor dimensions
    if np_array.ndim == 3:  # CHW format
        np_array = np.transpose(np_array, (1, 2, 0))  # Convert to HWC
    elif np_array.ndim == 2:  # HW format (grayscale)
        # Keep as is for grayscale
        pass
    else:
        print(f"Warning: Unexpected tensor dimension {np_array.ndim}")
    
    # Clamp values to [0, 1] range
    np_array = np.clip(np_array, 0, 1)
    
    return np_array

def plot_results(blurred_img, output_img, sharp_img, save_path=None):
    """Plot input, output, and ground truth images"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Convert tensors to numpy arrays
    blurred_np = tensor_to_numpy(blurred_img)
    output_np = tensor_to_numpy(output_img)
    sharp_np = tensor_to_numpy(sharp_img)
    
    # Plot images
    axes[0].imshow(blurred_np)
    axes[0].set_title('Blurred Input')
    axes[0].axis('off')
    
    axes[1].imshow(output_np)
    axes[1].set_title('Deblurred Output')
    axes[1].axis('off')
    
    axes[2].imshow(sharp_np)
    axes[2].set_title('Ground Truth')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Results saved to {save_path}")
    
    plt.show()

def compute_metrics(output, target):
    """Compute PSNR and SSIM metrics"""
    # Clamp values to valid range
    output_clamped = torch.clamp(output, 0.0, 1.0)
    target_clamped = torch.clamp(target, 0.0, 1.0)
    
    # Compute PSNR
    psnr_val = op.compute_psnr(output_clamped, target_clamped)
    
    # Compute SSIM
    ssim_val = op.compute_ssim(output_clamped, target_clamped)
    
    return psnr_val, ssim_val

def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Get current directory
    current_dir = os.getcwd()
    
    # Define paths
    model_path = os.path.join(current_dir, "CCUN.pth")
    blur_path = os.path.join(current_dir, "data/blur_36046.png")
    sharp_path = os.path.join(current_dir, "data/sharp_36046.png")
    
    # Check if files exist
    if not os.path.exists(blur_path):
        print(f"Error: Blurred image not found at {blur_path}")
        return
    if not os.path.exists(sharp_path):
        print(f"Error: Sharp image not found at {sharp_path}")
        return
    
    # Define transforms
    rgb_transform = transforms.Compose([
        transforms.CenterCrop((pt.img_H, pt.img_W)),
        transforms.ToTensor()
    ])
    
    gray_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])
    
    # Load images
    print("Loading images...")
    blurred_img = preprocess_image(blur_path, rgb_transform)
    sharp_img = preprocess_image(sharp_path, rgb_transform)
    
    # Load kernel if available
    kernel_img = None
    kernel_path = None
    if os.path.exists(kernel_path):
        kernel_img = preprocess_image(kernel_path, gray_transform)
        print("Kernel image loaded")
    #else:
    #    print("Warning: Kernel image not found")
    
    # Add batch dimension
    blurred_batch = blurred_img.unsqueeze(0).to(device)
    sharp_batch = sharp_img.unsqueeze(0).to(device)
    
    if kernel_img is not None:
        kernel_batch = kernel_img.unsqueeze(0).to(device)
    else:
        # Create a dummy kernel if not available
        kernel_batch = torch.zeros((1, 1, pt.kernel_size, pt.kernel_size)).to(device)
        k_start = pt.kernel_size // 2
        kernel_batch[:, :, k_start, k_start] = 1
    
    # Load model
    model = load_model(model_path, device)
    
    # Run inference
    print("Running inference...")
    with torch.no_grad():
        U_real, H_hat, U_first_real, U_first, U = model(blurred_batch)
        output = U_real  # Final restored image
    
    # Remove batch dimension for plotting
    output_single = output.squeeze(0)
    blurred_single = blurred_batch.squeeze(0)
    sharp_single = sharp_batch.squeeze(0)
    
    # Compute metrics
    print("Computing metrics...")
    psnr_val, ssim_val = compute_metrics(output_single, sharp_single)
    
    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    
    # Plot results
    print("Plotting results...")
    save_path = os.path.join(current_dir, "test_results.png")
    plot_results(blurred_single, output_single, sharp_single, save_path)
    
    # Additional analysis
    print("\nAdditional Analysis:")
    print(f"Output min/max: {output_single.min().item():.4f}/{output_single.max().item():.4f}")
    print(f"Sharp min/max: {sharp_single.min().item():.4f}/{sharp_single.max().item():.4f}")
    print(f"Blurred min/max: {blurred_single.min().item():.4f}/{blurred_single.max().item():.4f}")
    
    # Check for NaN values
    if torch.isnan(output_single).any():
        print("Warning: Output contains NaN values!")
    if torch.isinf(output_single).any():
        print("Warning: Output contains Inf values!")

if __name__ == "__main__":
    main()
