# %%
import os
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import parameters as pt

class BSDSDataset(Dataset):
    def __init__(self, blurry_dir, sharp_dir, kernel_dir, transform=None, kernel_transform=None):
        self.blurry_dir = blurry_dir
        self.sharp_dir = sharp_dir
        self.kernel_dir = kernel_dir
        self.transform = transform
        self.kernel_transform = kernel_transform if kernel_transform else transforms.ToTensor()

        # List all blurry images
        self.blurry_files = sorted([
            f for f in os.listdir(blurry_dir)
            if f.lower().endswith('.png')
        ])

        self.samples = []
        for bf in self.blurry_files:
            # Expected format: blurry_<imgname>_<kernel_id>.png
            parts = bf.replace('.png', '').split('_')  # ['blurry', '3096', '0']
            base_name = parts[1]                       # '3096'
            kernel_id = parts[2]                       # '0'

            sharp_name = f"sharp_{base_name}.png"
            kernel_name = f"Kernel_{kernel_id}.png"

            blur_path = os.path.join(blurry_dir, bf)
            sharp_path = os.path.join(sharp_dir, sharp_name)
            kernel_path = os.path.join(kernel_dir, kernel_name)

            self.samples.append((blur_path, sharp_path, kernel_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        blur_path, sharp_path, kernel_path = self.samples[idx]

        blur_img = Image.open(blur_path).convert("RGB")
        sharp_img = Image.open(sharp_path).convert("RGB")
        kernel_img = Image.open(kernel_path).convert("L")

        if self.transform:
            blur_img = self.transform(blur_img)
            sharp_img = self.transform(sharp_img)
        kernel_img = self.kernel_transform(kernel_img)

        return blur_img, sharp_img, kernel_img
    
train_transform = transforms.Compose([
    transforms.Resize((pt.img_H, pt.img_W)),
    transforms.ToTensor()
])

# %%
