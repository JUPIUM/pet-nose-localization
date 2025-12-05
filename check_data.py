import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torchvision
from dataset import PetNoseDataset

# Reality Check Script
DATASET_DIR = './oxford-iiit-pet-noses/'
IMG_DIR = DATASET_DIR + 'images-original/images/'
TRAIN_LABELS = DATASET_DIR + 'train_noses.txt'

def check_data():
    print("Running Data Reality Check...")
    # Enable augmentation to check if it works
    dataset = PetNoseDataset(IMG_DIR, TRAIN_LABELS, augment=True)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    inv_normalize = torchvision.transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    images, labels, names = next(iter(loader))

    print(f"Batch tensor shape: {images.shape}")
    print(f"Labels tensor shape: {labels.shape}")

    for i in range(len(images)):
        print(f"Image: {names[i]}, Coords: {labels[i].numpy()}")

        img = inv_normalize(images[i])
        img = np.clip(img.permute(1, 2, 0).numpy(), 0, 1)

        plt.figure()
        plt.imshow(img)
        # Plot ground truth nose
        plt.scatter(labels[i][0], labels[i][1], c='red', s=50, marker='x')
        plt.title(f"Check: {names[i]}")
        plt.savefig(f"check_data_{i}.png")
        plt.close()

    print("Reality check complete. Verified 4 images and saved to check_data_*.png")

if __name__ == '__main__':
    check_data()
