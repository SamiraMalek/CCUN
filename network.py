"""

This module implements the CCUN architecture for blind image deconvolution.
The network combines unrolled optimization with deep learning to jointly estimate
both the blur kernel and the sharp image from a blurred observation.

The CCUN framework consists of two main stages:
1. Kernel estimation stage (L iterations): Estimates the blur kernel H
2. Image restoration stage (T iterations): Recovers the sharp image U

"""

# Import required libraries
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F
import operations as op
import parameters as pt
import numpy as np


class CCUN(nn.Module):
    """
    Cascade, Convergent, Unrolled Deep Neural Network for Blind Image Deconvolution.
    
    This class implements the CCUN architecture that unrolls optimization algorithms
    into deep neural networks. The network jointly estimates blur kernels and sharp
    images through alternating optimization in the frequency domain.
    
    Architecture Overview:
    - Stage 1 (L iterations): Kernel estimation using learned filters f_l
    - Stage 2 (T iterations): Image restoration using learned filters d_t
    - All operations performed in frequency domain for computational efficiency
    
    Args:
        L (int): Number of unrolled iterations for kernel estimation
        T (int): Number of unrolled iterations for image restoration  
        M (int): Dimension parameter for kernel estimation filters
        C (int): Dimension parameter for image restoration filters
        mu (float): Step size parameter for optimization
        lmbd (float): Regularization parameter for sparse constraints
        h_init (torch.Tensor, optional): Initial kernel estimate
        device (str): Device for computation ("cuda" or "cpu")
    """
    
    def __init__(self, L=pt.L, T=pt.T, M=pt.M, C=pt.C, mu=pt.mu, lmbd=pt.lmbd, h_init=None, device="cuda"):
        super(CCUN, self).__init__()
        
        # Store hyperparameters
        self.L = L  # Number of kernel estimation iterations
        self.T = T  # Number of image restoration iterations
        self.M = M  # Dimension for kernel estimation filters
        self.C = C  # Dimension for image restoration filters
        self.mu = mu  # Step size parameter
        
        # Regularization parameter (ensure it's on correct device)
        self.lmbd = torch.tensor(lmbd, device=device)
        
        # Initial kernel estimate (move to device if provided)
        self.h_init = h_init.to(device) if h_init is not None else None

        # =============================================================================
        # LEARNABLE PARAMETERS
        # =============================================================================
        
        # Stage 1: Kernel estimation parameters
        self.alpha = nn.Parameter(pt.alpha_init_scale * torch.ones(L))  # Regularization weights for kernel estimation
        self.beta = nn.Parameter(pt.beta_init_scale * torch.ones(T))   # Regularization weights for image restoration
        
        # Kernel estimation filters in frequency domain
        # f_l: Iterative filters for kernel estimation (L x M x C x H x W//2+1)
        self.f_l = nn.Parameter(torch.rand((self.L, self.M, pt.channel, pt.img_H, pt.img_W//2+1)))
        # f_l_star: Base filter for kernel estimation (M x C x H x W//2+1)
        self.f_l_star = nn.Parameter(torch.rand((self.M, pt.channel, pt.img_H, pt.img_W//2+1)))
        
        # Image restoration filters in frequency domain
        # d_t: Iterative filters for image restoration (T x C x C x H x W//2+1)
        self.d_t = nn.Parameter(torch.rand((self.T, self.C, pt.channel, pt.img_H, pt.img_W//2+1)))
        # d_t_star: Base filter for image restoration (C x C x H x W//2+1)
        self.d_t_star = nn.Parameter(torch.rand((self.C, pt.channel, pt.img_H, pt.img_W//2+1)))

    def forward(self, z):
        """
        Forward pass of the CCUN network.
        
        This method implements the complete CCUN pipeline:
        1. Transform input to frequency domain
        2. Stage 1: Estimate blur kernel H through L iterations
        3. Stage 2: Restore sharp image U through T iterations
        4. Return final estimates in spatial domain
        
        Args:
            z (torch.Tensor): Blurred input image
                Shape: (batch_size, channels, height, width)
        
        Returns:
            tuple: Contains the following outputs:
                - U_real (torch.Tensor): Final restored image in spatial domain
                - H_hat (torch.Tensor): Estimated blur kernel in spatial domain
                - U_first_real (torch.Tensor): First-stage image estimate
        """
        # Get input dimensions and device
        _, channel, height, width = z.shape
        device = z.device

        # Transform input to frequency domain using real FFT
        Z = torch.fft.rfft2(z, dim=(-2, -1))
        
        # =============================================================================
        # STAGE 1: KERNEL ESTIMATION (L iterations)
        # =============================================================================
        
        # Initialize kernel estimate H in frequency domain
        H = op.pad_and_rearrange_filter(self.h_init, height, width).to(device)
        
        # Initialize intermediate variable G for kernel estimation
        G = torch.ones((self.M, *Z.shape), dtype=torch.complex64, device=device)
        
        # Kernel estimation iterations
        for l in range(self.L):
            # Update G using learned filters and regularization
            # G = (H* * f_l * Z) / (|H|² + λ)
            G = (torch.conj(H) * ((self.f_l[l].to(device)*(1/(l+1)) + self.f_l_star).unsqueeze(1)* Z)) / (torch.abs(H) ** 2 + self.lmbd)

            # Update kernel estimate H
            # H = Σ(G* * f_l * Z) / Σ(|G|² + α)
            H = torch.sum(torch.sum(torch.conj(G) * ((self.f_l[l].to(device)*(1/(l+1)) + self.f_l_star).unsqueeze(1) * Z), dim=0), dim=-3).unsqueeze(-3)
            H /= torch.sum((torch.sum(torch.abs(G) ** 2, dim=0) + torch.abs(self.alpha[l].to(device))+ pt.epsilon), dim=-3).unsqueeze(-3)
            
            # Apply spatial constraints: crop to kernel region and apply ReLU
            H = torch.fft.ifftshift(torch.fft.irfft2(H, dim=(-2, -1)).real, dim=(-2, -1))
            H = F.relu(H[:, :, pt.krnl_strt_x:pt.krnl_strt_x + pt.kernel_size, pt.krnl_strt_y:pt.krnl_strt_y + pt.kernel_size])
            
            # Transform back to frequency domain for next iteration
            H = op.pad_and_rearrange_filter(H, height, width).to(device)

        # Normalize estimated kernel
        H_hat = H / (torch.linalg.norm(torch.fft.irfft2(H, dim=(-2, -1)).real, ord=1, dim=(-2, -1), keepdim=True)+ pt.epsilon)
        
        # Normalize intermediate variable G
        G_hat = G * (torch.linalg.norm(torch.fft.irfft2(H, dim=(-2, -1)).real, ord=1, dim=(-2, -1), keepdim=True))

        # =============================================================================
        # STAGE 2: IMAGE RESTORATION (T iterations)
        # =============================================================================
        
        # Precompute filter norms and correlations for efficiency
        F_norm_sum = torch.sum(torch.abs(self.f_l[self.L-1]*(1/(self.L))+ self.f_l_star)**2, dim=0)
        G_F_sum = torch.sum(G_hat * torch.conj(self.f_l[self.L-1]*(1/(self.L))+ self.f_l_star).unsqueeze(1), dim=0)

        # Initialize first image estimate U_first
        # U_first = (G_F_sum + μ/β * H* * Z) / (F_norm_sum + μ/β * |H|²)
        U_first = G_F_sum + 1e0*(self.mu / (torch.abs(self.beta[0])+ pt.epsilon)) * torch.conj(H_hat) * Z
        U_first /= (F_norm_sum + 1e0*(self.mu / (torch.abs(self.beta[0])+ pt.epsilon)) * torch.abs(H_hat) ** 2 + pt.epsilon)
        
        # Initialize variables for iterative restoration
        U = torch.ones_like(Z, dtype=torch.complex64, device=device)
        W = (self.d_t[0]+self.d_t_star).unsqueeze(1).to(device) * U_first
        
        # Image restoration iterations
        for t in range(self.T):
            # Update image estimate U
            # U = Σ(d_t* * W) + G_F_sum + μ/β * H* * Z
            U = torch.sum(torch.conj(((self.d_t[t] * 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device))) * W, dim=0) + G_F_sum + (self.mu / (torch.abs(self.beta[t])+ pt.epsilon)) * torch.conj(H_hat) * Z
            U /= (torch.sum(torch.abs(((self.d_t[t] * 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device))) ** 2, dim=0) + F_norm_sum + (self.mu / (torch.abs(self.beta[t])+ pt.epsilon)) * torch.abs(H_hat) ** 2 + pt.epsilon)

            # Update auxiliary variable W with soft thresholding
            # W = FFT(soft_threshold(FFT⁻¹(d_t * U), 1/β))
            W = torch.fft.rfft2(op.soft_thresholding(torch.fft.irfft2(((self.d_t[t]* 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device)) * U, dim=(-2, -1)).real, 1 / (torch.abs(self.beta[t])+1e-8)), dim=(-2, -1))
            
        # =============================================================================
        # OUTPUT PREPARATION
        # =============================================================================
        
        # Convert kernel estimate to spatial domain and crop to kernel region
        H_hat = torch.fft.ifftshift(torch.fft.irfft2(H_hat, dim=(-2, -1)).real, dim=(-2, -1))
        H_hat = H_hat[:, :, pt.krnl_strt_x:pt.krnl_strt_x + pt.kernel_size, pt.krnl_strt_y:pt.krnl_strt_y + pt.kernel_size]
        
        # Convert image estimates to spatial domain
        U_real = torch.fft.irfft2(U, dim=(-2, -1)).real
        U_first_real = torch.fft.irfft2(U_first, dim=(-2, -1)).real
        
        return U_real, H_hat, U_first_real, U_first, U 