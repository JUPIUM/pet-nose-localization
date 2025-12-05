import torch
import numpy as np
from torch.utils.data import DataLoader
import argparse
import matplotlib.pyplot as plt
import torchvision

from dataset import PetNoseDataset
from model import SnoutNet
from model_alexnet import get_alexnet_snout
from model_vgg import get_vgg_snout

DATASET_DIR = './oxford-iiit-pet-noses/'
IMG_DIR = DATASET_DIR + 'images-original/images/'
TEST_LABELS = DATASET_DIR + 'test_noses.txt'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_models(snout_path, alex_path, vgg_path):
    m1 = SnoutNet().to(DEVICE)
    m1.load_state_dict(torch.load(snout_path, map_location=DEVICE))
    m1.eval()

    m2 = get_alexnet_snout().to(DEVICE)
    m2.load_state_dict(torch.load(alex_path, map_location=DEVICE))
    m2.eval()

    m3 = get_vgg_snout().to(DEVICE)
    m3.load_state_dict(torch.load(vgg_path, map_location=DEVICE))
    m3.eval()

    return m1, m2, m3

def test_ensemble(models, test_loader):
    m1, m2, m3 = models
    distances = []
    print("Testing Ensemble...")
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            o1 = m1(images)
            o2 = m2(images)
            o3 = m3(images)

            # Average predictions
            outputs = (o1 + o2 + o3) / 3.0

            dists = torch.norm(outputs - labels, p=2, dim=1)
            distances.extend(dists.cpu().numpy())

    distances = np.array(distances)
    print(f"\\n--- Ensemble Localization Accuracy ---")
    print(f"Min: {np.min(distances):.4f}")
    print(f"Max: {np.max(distances):.4f}")
    print(f"Mean: {np.mean(distances):.4f}")
    print(f"Std Dev: {np.std(distances):.4f}")
    print("--------------------------------------")

def visualize_ensemble(models, test_loader, num_samples=4):
    m1, m2, m3 = models
    inv_normalize = torchvision.transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    count = 0
    with torch.no_grad():
        for images, labels, img_names in test_loader:
            if count >= num_samples: break
            images_dev = images.to(DEVICE)

            o1 = m1(images_dev)
            o2 = m2(images_dev)
            o3 = m3(images_dev)
            outputs = ((o1 + o2 + o3) / 3.0).cpu()

            for i in range(len(images)):
                if count >= num_samples: break
                img = inv_normalize(images[i])
                img = np.clip(img.permute(1, 2, 0).numpy(), 0, 1)
                gt = labels[i].numpy()
                pred = outputs[i].numpy()

                plt.figure()
                plt.imshow(img)
                plt.scatter(gt[0], gt[1], c='green', marker='o', label='GT')
                plt.scatter(pred[0], pred[1], c='blue', marker='+', label='Ensemble')
                plt.legend()
                plt.title(f"Ensemble: {img_names[i]}")
                plt.savefig(f"vis_ensemble_{count}.png")
                plt.close()
                count += 1

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['test', 'visualize'])
    # Assumes standard naming from the command files
    parser.add_argument('--s_w', default='snoutnet_aug.pth')
    parser.add_argument('--a_w', default='alexnet_aug.pth')
    parser.add_argument('--v_w', default='vgg_aug.pth')
    args = parser.parse_args()

    test_dataset = PetNoseDataset(IMG_DIR, TEST_LABELS, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=32 if args.mode=='test' else 1, shuffle=(args.mode=='visualize'))

    models = load_models(args.s_w, args.a_w, args.v_w)

    if args.mode == 'test':
        test_ensemble(models, test_loader)
    else:
        visualize_ensemble(models, test_loader)
