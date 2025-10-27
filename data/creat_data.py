import torch
from torchvision import transforms
from PIL import Image
import os
import glob
import numpy as np
from pathlib import Path
from torchvision.utils import save_image

# Image and kernel dimensions
img_H, img_W = 320, 320

# Transforms
rgb_transform = transforms.Compose([
    transforms.CenterCrop((img_H, img_W)),
    transforms.ToTensor()
])

gray_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

def pad_and_rearrange_filter(filter_tensor, img_H, img_W):
    """Pad kernel to image size and compute FFT"""
    device = filter_tensor.device

    if filter_tensor.dim() == 3:
        C, H_f, W_f = filter_tensor.shape
        padded_filter = torch.zeros((C, img_H, img_W), dtype=filter_tensor.dtype, device=device)
        start_x = (img_H - H_f) // 2
        start_y = (img_W - W_f) // 2
        padded_filter[:, start_x:start_x + H_f, start_y:start_y + W_f] = filter_tensor
        return torch.fft.fft2(torch.fft.fftshift(padded_filter, dim=(-2, -1)), dim=(-2, -1))
    
    if filter_tensor.dim() == 2:
        H_f, W_f = filter_tensor.shape
        padded_filter = torch.zeros((img_H, img_W), dtype=filter_tensor.dtype, device=device)
        start_x = (img_H - H_f) // 2
        start_y = (img_W - W_f) // 2
        padded_filter[start_x:start_x + H_f, start_y:start_y + W_f] = filter_tensor
        return torch.fft.fft2(torch.fft.fftshift(padded_filter, dim=(-2, -1)), dim=(-2, -1))

def load_kernels(kernel_dir, num_kernels=10, start_kernel_idx=0):
    """Load and preprocess kernels"""
    kernels = []
    kernel_paths = []
    
    for i in range(start_kernel_idx, start_kernel_idx + num_kernels):
        kernel_path = os.path.join(kernel_dir, f"kernel_{i:05d}.png")
        if os.path.exists(kernel_path):
            kernel_img = Image.open(kernel_path).convert("L")
            kernel_tensor = gray_transform(kernel_img)
            
            # Normalize kernel: ||kernel||_1 = 1
            kernel_tensor /= kernel_tensor.sum()
            
            # Compute FFT of padded kernel
            F_kernel = pad_and_rearrange_filter(kernel_tensor, img_H, img_W)
            
            kernels.append(F_kernel)
            kernel_paths.append(kernel_path)
            print(f"Loaded kernel {i}: {os.path.basename(kernel_path)}")
        else:
            print(f"Warning: Kernel not found: {kernel_path}")
    
    return kernels, kernel_paths

def create_blurred_image(sharp_img_path, F_kernel, noise_std=0.02):
    """Create a blurred version of the sharp image using the given kernel"""
    try:
        # Load and transform sharp image
        sharp_img = Image.open(sharp_img_path).convert("RGB")
        rgb_tensor = rgb_transform(sharp_img)
        
        # FFT of sharp image
        F_img = torch.fft.fft2(rgb_tensor, dim=(-2, -1))
        
        # Frequency-domain multiplication (convolution)
        F_blurred = F_kernel * F_img
        
        # Inverse FFT to get blurred image
        blurred = torch.fft.ifft2(F_blurred, dim=(-2, -1)).real
        
        # Add Gaussian noise
        noise = torch.randn_like(blurred) * noise_std
        blurred = blurred + noise
        
        # Clamp to valid image range
        blurred = blurred.clamp(0.0, 1.0)
        
        return blurred
        
    except Exception as e:
        print(f"Error processing image {sharp_img_path}: {str(e)}")
        return None

def generate_blur_dataset(sharp_dir, kernel_dir, output_dir, num_kernels=10, noise_std=0.01, start_kernel_idx=0):
    """
    Generate blurry images for each sharp image using multiple kernels
    
    Args:
        sharp_dir (str): Directory containing sharp images
        kernel_dir (str): Directory containing kernel images
        output_dir (str): Directory to save blurred images
        num_kernels (int): Number of kernels to use (default: 10)
        noise_std (float): Standard deviation of Gaussian noise (default: 0.01)
        start_kernel_idx (int): Starting kernel index (default: 0)
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all sharp images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    sharp_images = []
    
    for ext in image_extensions:
        sharp_images.extend(glob.glob(os.path.join(sharp_dir, ext)))
        sharp_images.extend(glob.glob(os.path.join(sharp_dir, ext.upper())))
    
    sharp_images.sort()
    
    print(f"Found {len(sharp_images)} sharp images")
    
    # Load kernels
    print(f"Loading {num_kernels} kernels starting from index {start_kernel_idx}...")
    kernels, kernel_paths = load_kernels(kernel_dir, num_kernels, start_kernel_idx)
    
    if not kernels:
        print("No kernels loaded. Exiting.")
        return
    
    print(f"Successfully loaded {len(kernels)} kernels")
    
    # Process each sharp image with each kernel
    total_combinations = len(sharp_images) * len(kernels)
    processed_count = 0
    failed_count = 0
    
    print(f"Starting to process {total_combinations} image-kernel combinations...")
    
    for img_idx, sharp_img_path in enumerate(sharp_images):
        img_name = os.path.splitext(os.path.basename(sharp_img_path))[0]
        
        for k, F_kernel in enumerate(kernels):
            kernel_idx = k + start_kernel_idx
            try:
                # Create blurred image
                blurred_tensor = create_blurred_image(sharp_img_path, F_kernel, noise_std)
                
                if blurred_tensor is not None:
                    # Convert to PIL and save
                    #blurred_pil = tensor_to_pil(blurred_tensor)
                    
                    # Generate output filename
                    output_filename = f"{img_name}_kernel_{kernel_idx:05d}.jpg"
                    output_path = os.path.join(output_dir, output_filename)
                    
                    # Save image
                    #blurred_pil.save(output_path, 'JPEG', quality=95)
                    save_image(blurred_tensor, output_path)
                    processed_count += 1
                    
                    # Print progress every 50 images
                    if processed_count % 50 == 0:
                        print(f"Processed {processed_count}/{total_combinations} combinations...")
                else:
                    failed_count += 1
                    
            except Exception as e:
                print(f"Error processing {img_name} with kernel {kernel_idx}: {str(e)}")
                failed_count += 1
                continue
    
    print(f"\nProcessing complete!")
    print(f"Successfully processed: {processed_count} image-kernel combinations")
    print(f"Failed: {failed_count} combinations")
    print(f"Blurred images saved to: {output_dir}")

def main():
    # Define paths for test images
    sharp_images_dir = "/Users/samiramalek/Documents/PHD_Projects/PADNet/creating_data/train_sharp_image_320_BSDS"
    kernels_dir = "/Users/samiramalek/Documents/PHD_Projects/Phase_Unrolling/NonlinearKernel"
    output_dir = "/Users/samiramalek/Documents/PHD_Projects/PADNet/creating_data/train_blur_320_BSDS"
    
    # Check if directories exist
    if not os.path.exists(sharp_images_dir):
        print(f"Error: Sharp images directory does not exist: {sharp_images_dir}")
        return
    
    if not os.path.exists(kernels_dir):
        print(f"Error: Kernels directory does not exist: {kernels_dir}")
        return
    
    # Generate blur dataset for test images with kernels 10-14
    generate_blur_dataset(
        sharp_dir=sharp_images_dir,
        kernel_dir=kernels_dir,
        output_dir=output_dir,
        num_kernels=10,
        noise_std=0.01,
        start_kernel_idx=98
    )

if __name__ == "__main__":
    main()
