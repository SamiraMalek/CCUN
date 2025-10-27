
"""

This module generates linear motion blur kernels for blind image deconvolution experiments.
It creates kernels with random lengths (1-10) and random angles (0-90 degrees), then
pads them to a standard 10x10 size for consistent processing.

"""

import numpy as np
import cv2
import os
import random
from pathlib import Path


def motion_blur_kernel(length=4, angle=10):
    """
    Generate a linear motion blur kernel with specified length and angle.
    
    This function creates a linear motion blur kernel by first generating a horizontal
    line of ones, then rotating it to the desired angle. The kernel is normalized
    to ensure proper convolution properties.
    
    Args:
        length (int): Length of the motion blur line (1-10)
        angle (float): Rotation angle in degrees (0-90)
    
    Returns:
        np.ndarray: Normalized motion blur kernel of size (length, length)
    """
    # Create initial horizontal line kernel
    kernel = np.zeros((length, length))
    kernel[length // 2, :] = np.ones(length)
    
    # Rotate the kernel to desired angle
    center = (length // 2, length // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot_mat, (length, length))
    
    # Normalize kernel to sum to 1
    kernel /= np.sum(kernel)
    return kernel


def pad_kernel_to_size(kernel, target_size=10):
    """
    Pad a kernel to a target size by centering it in a larger zero matrix.
    
    This function takes a kernel of arbitrary size and pads it to a standard
    target size (10x10) by placing it in the center of a zero matrix. This
    ensures all kernels have consistent dimensions for processing.
    
    Args:
        kernel (np.ndarray): Input kernel to be padded
        target_size (int): Target size for the padded kernel (default: 10)
    
    Returns:
        np.ndarray: Padded kernel of size (target_size, target_size)
    """
    # Get original kernel dimensions
    orig_h, orig_w = kernel.shape
    
    # Create target-sized zero matrix
    padded_kernel = np.zeros((target_size, target_size))
    
    # Calculate starting positions for centering
    start_h = (target_size - orig_h) // 2
    start_w = (target_size - orig_w) // 2
    
    # Place original kernel in center
    padded_kernel[start_h:start_h + orig_h, start_w:start_w + orig_w] = kernel
    
    return padded_kernel


def generate_kernel_dataset(num_kernels=50, output_dir="linear_kernels", target_size=10):
    """
    Generate a dataset of linear motion blur kernels with random parameters.
    
    This function generates multiple motion blur kernels with random lengths and angles,
    pads them to a standard size, and saves them as individual files in a specified
    directory. Each kernel is saved as a numpy array file (.npy) for easy loading.
    
    Args:
        num_kernels (int): Number of kernels to generate (default: 50)
        output_dir (str): Directory to save the kernels (default: "linear_kernels")
        target_size (int): Target size for padded kernels (default: 10)
    
    Returns:
        list: List of generated kernel filenames
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Set random seed for reproducibility (optional)
    random.seed(42)
    np.random.seed(42)
    
    generated_files = []
    
    print(f"Generating {num_kernels} linear motion blur kernels...")
    print(f"Output directory: {output_path.absolute()}")
    print(f"Target kernel size: {target_size}x{target_size}")
    print("-" * 50)
    
    for i in range(num_kernels):
        # Generate random parameters
        length = random.randint(1, 10)  # Random length from 1 to 10
        angle = random.uniform(0, 90)    # Random angle from 0 to 90 degrees
        
        # Generate the motion blur kernel
        kernel = motion_blur_kernel(length, angle)
        
        # Pad kernel to target size
        padded_kernel = pad_kernel_to_size(kernel, target_size)
        
        # Save kernel to file
        filename = f"kernel_{i+1:03d}_len{length}_ang{angle:.1f}.npy"
        filepath = output_path / filename
        
        np.save(filepath, padded_kernel)
        generated_files.append(filename)
        
        # Print progress
        if (i + 1) % 10 == 0 or i == 0:
            print(f"Generated kernel {i+1:3d}/{num_kernels}: "
                  f"length={length}, angle={angle:.1f}°, file={filename}")
    
    print("-" * 50)
    print(f"Successfully generated {num_kernels} kernels in '{output_dir}' directory")
    print(f"Kernel size: {target_size}x{target_size} pixels")
    print(f"Length range: 1-10 pixels")
    print(f"Angle range: 0-90 degrees")
    
    return generated_files


def load_kernel(filepath):
    """
    Load a kernel from a saved .npy file.
    
    Args:
        filepath (str): Path to the kernel file
    
    Returns:
        np.ndarray: Loaded kernel array
    """
    return np.load(filepath)


def visualize_kernel(kernel, title="Motion Blur Kernel"):
    """
    Visualize a kernel using matplotlib (optional visualization function).
    
    Args:
        kernel (np.ndarray): Kernel to visualize
        title (str): Title for the plot
    """
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(6, 6))
        plt.imshow(kernel, cmap='gray', interpolation='nearest')
        plt.colorbar()
        plt.title(title)
        plt.xlabel('Width')
        plt.ylabel('Height')
        plt.show()
    except ImportError:
        print("Matplotlib not available for visualization")


if __name__ == "__main__":
    # Generate the kernel dataset
    kernel_files = generate_kernel_dataset(
        num_kernels=1000,
        output_dir="linear_kernels",
        target_size=10
    )
    
    # Optional: Load and visualize a few kernels
    print("\nExample kernels:")
    for i in [0, 10, 25, 49]:  # Show first, 11th, 26th, and last kernel
        if i < len(kernel_files):
            kernel_path = Path("linear_kernels") / kernel_files[i]
            kernel = load_kernel(kernel_path)
            print(f"Kernel {i+1}: shape={kernel.shape}, sum={np.sum(kernel):.6f}")
