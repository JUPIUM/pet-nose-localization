import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
import random

class PetNoseDataset(Dataset):
    def __init__(self, img_dir, labels_file, augment=False, target_size=(227, 227)):
        self.img_dir = img_dir
        self.target_size = target_size
        self.augment = augment
        self.data = []

        with open(labels_file, 'r') as f:
            for line in f:
                # Parse line: filename.jpg,"(u, v)"
                parts = line.strip().split(',')
                img_name = parts[0]
                # Combine remaining parts in case of extra commas, though unlikely here
                coords_str = ",".join(parts[1:]).replace('"', '').replace('(', '').replace(')', '')
                u, v = map(int, coords_str.split(','))
                self.data.append((img_name, np.array([u, v], dtype=np.float32)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, coords = self.data[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Load image
        try:
            img = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
             # Fallback for potential missing files if dataset isn't perfect
             print(f"Warning: {img_path} not found. Skipping.")
             return self.__getitem__((idx + 1) % len(self))

        w_orig, h_orig = img.size
        u_orig, v_orig = coords

        # Resize image to target size
        img = TF.resize(img, self.target_size)

        # Rescale coordinates to match new image size
        u_new = u_orig * (self.target_size[0] / w_orig)
        v_new = v_orig * (self.target_size[1] / h_orig)
        coords_new = torch.tensor([u_new, v_new], dtype=torch.float32)

        # Apply augmentations if enabled
        if self.augment:
            # Augmentation 1: Random Horizontal Flip
            if random.random() > 0.5:
                img = TF.hflip(img)
                coords_new[0] = self.target_size[0] - coords_new[0]

            # Augmentation 2: Color Jitter (does not affect coordinates)
            color_jitter = torch.nn.Sequential(
                torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
            )
            img = color_jitter(img)

        # Convert to tensor and normalize (standard ImageNet normalization is good practice)
        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        return img, coords_new, img_name

import torchvision
