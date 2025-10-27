"""
Operations module for Cascade, Convergent, Unrolled Deep Neural Networks (CCUN) 
for Blind Image Deconvolution.

This module contains essential operations used in the CCUN framework:
- Filter padding and frequency domain transformation
- Soft thresholding for sparse regularization
- Image quality metrics (PSNR and SSIM)

"""

import torch
import torch.nn.functional as F


def pad_and_rearrange_filter(filter_tensor, img_H, img_W):
    """
    Pad a convolution kernel/filter to match image dimensions and transform to frequency domain.
    
    This function is crucial for the CCUN framework as it prepares convolution kernels
    for frequency domain operations, which are essential for efficient deconvolution.
    The padding ensures the filter has the same spatial dimensions as the target image,
    and the FFT transformation enables convolution in the frequency domain.
    
    Args:
        filter_tensor (torch.Tensor): Input filter/kernel tensor
            - 3D tensor: (C, H_f, W_f) for single filter
            - 4D tensor: (iter, C, H_f, W_f) for iterative filters
        img_H (int): Target image height
        img_W (int): Target image width
    
    Returns:
        torch.Tensor: Frequency domain representation of the padded filter
            - 3D case: (C, img_H, img_W//2 + 1) - real FFT output
            - 4D case: (iter, C, img_H, img_W//2 + 1) - real FFT output
    
    Note:
        Uses real FFT (rfft2) for efficiency since convolution kernels are real-valued.
        The fftshift operation centers the filter before FFT transformation.
    """
    device = filter_tensor.device  # Preserve device consistency

    if filter_tensor.dim() == 3:
        # Single filter case: (C, H_f, W_f)
        C, H_f, W_f = filter_tensor.shape
        padded_filter = torch.zeros((C, img_H, img_W), dtype=filter_tensor.dtype, device=device)
        
        # Calculate centering offsets for symmetric padding
        start_x = (img_H - H_f) // 2
        start_y = (img_W - W_f) // 2
        
        # Place filter in center of padded tensor
        padded_filter[:, start_x:start_x + H_f, start_y:start_y + W_f] = filter_tensor
        
        # Transform to frequency domain: fftshift -> rfft2
        return torch.fft.rfft2(torch.fft.fftshift(padded_filter, dim=(-2, -1)), dim=(-2, -1))

    elif filter_tensor.dim() == 4:
        # Multiple filters case: (iter, C, H_f, W_f) - for iterative algorithms
        iter, C, H_f, W_f = filter_tensor.shape
        padded_filter = torch.zeros((iter, C, img_H, img_W), dtype=filter_tensor.dtype, device=device)
        
        # Calculate centering offsets for symmetric padding
        start_x = (img_H - H_f) // 2
        start_y = (img_W - W_f) // 2
        
        # Place each filter in center of padded tensor
        padded_filter[:, :, start_x:start_x + H_f, start_y:start_y + W_f] = filter_tensor
        
        # Transform to frequency domain: fftshift -> rfft2
        return torch.fft.rfft2(torch.fft.fftshift(padded_filter, dim=(-2, -1)), dim=(-2, -1))

def soft_thresholding(x, lambd):
    """
    Apply soft thresholding operation for sparse regularization.
    
    Soft thresholding is a key component in sparse optimization and is used in the CCUN
    framework to promote sparsity in the learned representations. It acts as a shrinkage
    operator that reduces small values towards zero while preserving larger values.
    
    Mathematical definition:
        S_λ(x) = sign(x) * max(|x| - λ, 0)
    
    This implementation uses ReLU operations for computational efficiency:
        S_λ(x) = ReLU(x - λ) - ReLU(-x - λ)
    
    Args:
        x (torch.Tensor): Input tensor to be thresholded
        lambd (float): Threshold parameter (λ > 0)
            - Larger values promote more sparsity
            - Smaller values preserve more details
    
    Returns:
        torch.Tensor: Soft-thresholded tensor with same shape as input
    
    Note:
        This function is differentiable and can be used in gradient-based optimization.
        The thresholding operation is applied element-wise.
    """
    # Alternative implementation (commented out):
    # return torch.sign(x) * torch.maximum(torch.abs(x) - lambd, torch.tensor(0.0, device=x.device))
    
    # Efficient implementation using ReLU operations
    return F.relu(x - lambd) - F.relu(-x - lambd)


def compute_psnr(img1, img2, data_range=1.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) between two images.
    
    PSNR is a widely used metric for evaluating image quality in deconvolution tasks.
    It measures the ratio between the maximum possible power of a signal and the power
    of corrupting noise. Higher PSNR values indicate better image quality.
    
    Mathematical definition:
        PSNR = 10 * log₁₀(MAX² / MSE)
        where MAX is the maximum possible pixel value and MSE is the mean squared error
    
    Args:
        img1 (torch.Tensor): Reference/ground truth image
        img2 (torch.Tensor): Reconstructed/test image
        data_range (float, optional): Maximum possible pixel value. Defaults to 1.0.
            - Use 1.0 for normalized images [0, 1]
            - Use 255.0 for 8-bit images [0, 255]
    
    Returns:
        float: PSNR value in decibels (dB)
            - Higher values indicate better quality
            - Typical range: 20-40 dB for good quality images
            - Returns infinity for perfect match (MSE = 0)
    
    Note:
        Both input images should have the same dimensions and data type.
        PSNR is sensitive to global intensity differences but less sensitive to
        structural differences compared to SSIM.
    """
    # Calculate Mean Squared Error (MSE)
    mse = torch.mean((img1 - img2) ** 2)
    
    # Handle perfect match case
    if mse == 0:
        return float('inf')  # Perfect match
    
    # Compute PSNR in decibels
    psnr = 10 * torch.log10((data_range ** 2) / mse)
    return psnr.item()


def compute_ssim(img1, img2, data_range=1.0, K1=0.01, K2=0.03, window_size=11):
    """
    Compute Structural Similarity Index (SSIM) between two images.
    
    SSIM is a perceptual quality metric that compares structural information between
    images. Unlike PSNR, SSIM considers luminance, contrast, and structure separately,
    making it more aligned with human visual perception. It's particularly useful for
    evaluating deconvolution results as it captures structural preservation.
    
    Mathematical definition:
        SSIM(x,y) = [l(x,y)]^α · [c(x,y)]^β · [s(x,y)]^γ
        
        where:
        - l(x,y) = (2μₓμᵧ + C₁) / (μₓ² + μᵧ² + C₁)     [luminance]
        - c(x,y) = (2σₓσᵧ + C₂) / (σₓ² + σᵧ² + C₂)     [contrast]  
        - s(x,y) = (σₓᵧ + C₃) / (σₓσᵧ + C₃)            [structure]
        
        With α=β=γ=1 and C₃=C₂/2, this simplifies to the implemented formula.
    
    Args:
        img1 (torch.Tensor): Reference/ground truth image
        img2 (torch.Tensor): Reconstructed/test image
        data_range (float, optional): Maximum possible pixel value. Defaults to 1.0.
        K1 (float, optional): Constant for luminance stability. Defaults to 0.01.
        K2 (float, optional): Constant for contrast stability. Defaults to 0.03.
        window_size (int, optional): Size of the sliding window. Defaults to 11.
            - Must be odd number
            - Larger windows provide more global assessment
    
    Returns:
        float: SSIM value in range [0, 1]
            - 1.0 indicates perfect structural similarity
            - 0.0 indicates no structural similarity
            - Typical range: 0.7-0.95 for good quality images
    
    Note:
        Both input images should have the same dimensions and data type.
        SSIM is more perceptually relevant than PSNR but computationally more expensive.
        The implementation uses average pooling for efficient local statistics computation.
    """
    # Define stability constants to avoid division by zero
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    # Compute local means using average pooling
    mu1 = F.avg_pool2d(img1, kernel_size=window_size, stride=1, padding=window_size // 2)
    mu2 = F.avg_pool2d(img2, kernel_size=window_size, stride=1, padding=window_size // 2)

    # Compute local variances and covariance
    # Var(X) = E[X²] - E[X]²
    sigma1_sq = F.avg_pool2d(img1 ** 2, kernel_size=window_size, stride=1, padding=window_size // 2) - mu1 ** 2
    sigma2_sq = F.avg_pool2d(img2 ** 2, kernel_size=window_size, stride=1, padding=window_size // 2) - mu2 ** 2
    # Cov(X,Y) = E[XY] - E[X]E[Y]
    sigma12 = F.avg_pool2d(img1 * img2, kernel_size=window_size, stride=1, padding=window_size // 2) - mu1 * mu2

    # Compute SSIM map using the simplified formula
    # SSIM = [(2μ₁μ₂ + C₁)(2σ₁₂ + C₂)] / [(μ₁² + μ₂² + C₁)(σ₁² + σ₂² + C₂)]
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    
    # Return mean SSIM across all local windows
    return ssim_map.mean().item()
