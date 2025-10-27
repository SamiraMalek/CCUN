# train for a batch of imgs
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F
import operations as op
import parameters as pt
import numpy as np

class CCUN(nn.Module):
    def __init__(self, L= pt.L, T= pt.T, M= pt.M, C= pt.C, mu= pt.mu, lmbd=pt.lmbd , h_init=None, device="cuda"):
        super(CCUN, self).__init__()
        self.L = L
        self.T = T
        self.M = M
        self.C = C
        self.mu = mu
        self.lmbd = torch.tensor(lmbd, device=device)  # Ensure lambda is on the correct device
        self.h_init = h_init.to(device) if h_init is not None else None  # Move h_init to device

        # Learnable parameters (move to device)
        self.alpha = nn.Parameter(pt.alpha_init_scale * torch.ones(L))
        self.beta = nn.Parameter(pt.beta_init_scale * torch.ones(T))
        #self.lmbd = nn.Parameter(pt.lmbd* torch.ones(self.M, 1, pt.channel, pt.img_H, pt.img_W))
        self.f_l = nn.Parameter(torch.rand((self.L, self.M, pt.channel, pt.img_H, pt.img_W//2+1))) 
        self.f_l_star = nn.Parameter(torch.rand((self.M, pt.channel, pt.img_H, pt.img_W//2+1))) 
        #self.f_l = nn.Parameter(filt_tensor_L) 
        self.d_t = nn.Parameter(torch.rand((self.T, self.C, pt.channel, pt.img_H, pt.img_W//2+1)))
        self.d_t_star = nn.Parameter(torch.rand((self.C, pt.channel, pt.img_H, pt.img_W//2+1)))
        #self.d_t = nn.Parameter(filt_tensor_T) 

    def forward(self, z):
        _, channel, height, width = z.shape
        device = z.device  # Ensure all computations happen on the same device

        Z = torch.fft.rfft2(z, dim=(-2, -1))
        #print("Z", Z.shape)
        H = op.pad_and_rearrange_filter(self.h_init, height, width).to(device) 
        G = torch.ones((self.M, *Z.shape), dtype=torch.complex64, device=device) 
        for l in range(self.L):
            G = (torch.conj(H) * ((self.f_l[l].to(device)*(1/(l+1)) + self.f_l_star).unsqueeze(1)* Z)) / (torch.abs(H) ** 2 + self.lmbd )

            H = torch.sum(torch.sum(torch.conj(G) * ((self.f_l[l].to(device)*(1/(l+1)) + self.f_l_star).unsqueeze(1) * Z), dim=0), dim=-3).unsqueeze(-3)
            H /= torch.sum((torch.sum(torch.abs(G) ** 2, dim=0) + torch.abs(self.alpha[l].to(device))+ pt.epsilon), dim=-3).unsqueeze(-3)    
            H = torch.fft.ifftshift(torch.fft.irfft2(H, dim=(-2, -1)).real, dim=(-2, -1))
            H = F.relu(H[ :,:, pt.krnl_strt_x:pt.krnl_strt_x + pt.kernel_size, pt.krnl_strt_y:pt.krnl_strt_y + pt.kernel_size])
            H = op.pad_and_rearrange_filter(H, height, width).to(device)
            

        H_hat = H / (torch.linalg.norm(torch.fft.irfft2(H, dim=(-2, -1)).real, ord=1, dim=(-2, -1), keepdim=True)+ pt.epsilon)
        G_hat = G * (torch.linalg.norm(torch.fft.irfft2(H, dim=(-2, -1)).real, ord=1, dim=(-2, -1), keepdim=True))

        F_norm_sum = torch.sum(torch.abs(self.f_l[self.L-1]*(1/(l+1)) + self.f_l_star)**2, dim=0)
        G_F_sum = torch.sum(G_hat * torch.conj(self.f_l[self.L-1]*(1/(l+1)) + self.f_l_star).unsqueeze(1), dim=0)

        U_first =  G_F_sum + 1e0*(self.mu / (torch.abs(self.beta[0])+ pt.epsilon)) * torch.conj(H_hat) * Z
        U_first /= (F_norm_sum + 1e0*(self.mu / (torch.abs(self.beta[0])+ pt.epsilon)) * torch.abs(H_hat) ** 2 + pt.epsilon)
        #U_list = []  # Store all U from each iteration
        U = torch.ones_like(Z, dtype=torch.complex64, device=device)  # Move U to the correct device
        W = (self.d_t[0]+self.d_t_star).unsqueeze(1).to(device) * U_first
        
        for t in range(self.T):
            U = torch.sum(torch.conj(((self.d_t[t] * 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device))) * W, dim=0) + G_F_sum + (self.mu / (torch.abs(self.beta[t])+ pt.epsilon)) * torch.conj(H_hat) * Z
            U /= (torch.sum(torch.abs(((self.d_t[t] * 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device))) ** 2, dim=0) + F_norm_sum + (self.mu / (torch.abs(self.beta[t])+ pt.epsilon)) * torch.abs(H_hat) ** 2 + pt.epsilon)

            W = torch.fft.rfft2(op.soft_thresholding(torch.fft.irfft2(((self.d_t[t]* 1/(t+1)+ self.d_t_star).unsqueeze(1).to(device)) * U, dim=(-2, -1)).real, 1 / (torch.abs(self.beta[t])+1e-8)), dim=(-2, -1))
            
        H_hat = torch.fft.ifftshift(torch.fft.irfft2(H_hat, dim=(-2, -1)).real, dim=(-2, -1))
        H_hat = H_hat[:, :, pt.krnl_strt_x:pt.krnl_strt_x + pt.kernel_size, pt.krnl_strt_y:pt.krnl_strt_y + pt.kernel_size]
        U_real = torch.fft.irfft2(U, dim=(-2, -1)).real
        U_first_real = torch.fft.irfft2(U_first, dim=(-2, -1)).real
        return U_real, H_hat, U_first_real,U_first, U 