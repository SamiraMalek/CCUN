
"""

This module contains all hyperparameters and configuration settings used throughout
the CCUN framework. These parameters control the network architecture, optimization
process, and image processing pipeline.

"""

# =============================================================================
# IMAGE AND KERNEL CONFIGURATION
# =============================================================================

# Image dimensions
img_H = 320  # Image height in pixels
img_W = 320  # Image width in pixels

# Kernel/blur configuration
kernel_size = 10  # Size of the convolution kernel (assumed square)
kernel_max_scale = 0.01  # Maximum scaling factor for kernel initialization

# Kernel positioning (centered placement)
krnl_strt_x = (img_H - kernel_size) // 2  # Starting x-coordinate for kernel placement
krnl_strt_y = (img_W - kernel_size) // 2  # Starting y-coordinate for kernel placement

# =============================================================================
# NETWORK ARCHITECTURE PARAMETERS
# =============================================================================

# Unrolled network iterations
L = 25  # Number of unrolled iterations in the cascade network
T = 25  # Number of iterations for convergence (typically same as L)

# Network layer dimensions
M = 11  # Dimension parameter for network layers + 1 
C = 11  # Channel dimension parameter for network layers + 1

# =============================================================================
# OPTIMIZATION AND REGULARIZATION PARAMETERS
# =============================================================================

# Learning rates and step sizes
mu = 0.2  # Step size parameter for gradient descent updates
lmbd = 0.2  # Regularization parameter for sparse constraints

# Initialization scales
alpha_init_scale = 0.02  # Initialization scale for alpha parameters
beta_init_scale = 100  # Initialization scale for beta parameters

# =============================================================================
# DATA PROCESSING PARAMETERS
# =============================================================================

# Batch processing
batch_size = 16  # Number of images processed in each batch

# Image channels
channel = 3  # Number of image channels
# Note: 1 for grayscale images, 3 for RGB images

# Filter dimensions
filter_size = 320  # Size of filters in frequency domain (matches image size)

# Numerical stability
epsilon = 1e-8  # Small constant to prevent division by zero