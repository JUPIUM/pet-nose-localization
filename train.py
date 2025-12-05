import argparse
import os
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import PetNoseDataset
from model import SnoutNet
from model_alexnet import get_alexnet_snout
from model_vgg import get_vgg_snout

# Configuration
DATASET_DIR = './oxford-iiit-pet-noses/'
IMG_DIR = DATASET_DIR + 'images-original/images/'
TRAIN_LABELS = DATASET_DIR + 'train_noses.txt'
TEST_LABELS = DATASET_DIR + 'test_noses.txt'
BATCH_SIZE = 64
EPOCHS = 30 # Adjust as needed for convergence
LR = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_model(model_name):
    if model_name == 'snoutnet':
        return SnoutNet()
    elif model_name == 'alexnet':
        return get_alexnet_snout()
    elif model_name == 'vgg':
        return get_vgg_snout()
    else:
        raise ValueError(f"Unknown model: {model_name}")

def train(model, train_loader, test_loader, epochs, lr, save_path):
    model = model.to(DEVICE)
    
    criterion = nn.SmoothL1Loss()
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Added 'patience' and 'factor' for better control
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=0.1, patience=2
    )

    scaler = GradScaler(device = 'cuda', enabled=(DEVICE.type == 'cuda'))

    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')

    print(f"Starting training on {DEVICE}...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False)

        for images, labels, _ in train_loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()

            # --- Mixed Precision Forward Pass ---
            with autocast(device_type = 'cuda', enabled=(DEVICE.type == 'cuda')):
                outputs = model(images)
                loss = criterion(outputs, labels)

            # --- Mixed Precision Backward Pass ---
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        
        val_loop = tqdm(test_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False)

        with torch.no_grad():
            for images, labels, _ in val_loop:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                
                # Use autocast for validation as well (for speed)
                with autocast(device_type = 'cuda', enabled=(DEVICE.type == 'cuda')):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item() * images.size(0)

        epoch_val_loss = val_loss / len(test_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        scheduler.step(epoch_val_loss)

        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.1e}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  -> New best model saved to {save_path} (Val Loss: {best_val_loss:.4f})")


    print(f"Training finished. Best model saved to {save_path} (Val Loss: {best_val_loss:.4f})")

    # Plot loss
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Smooth L1 Loss')
    plt.title('Training Progress')
    plt.savefig(save_path.replace('.pth', '_loss.png'))
    print("Loss plot saved.")

def test(model, test_loader, load_path):
    model.load_state_dict(torch.load(load_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    distances = []
    print("Starting testing...")
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)

            # Calculate Euclidean distance for each image in batch
            # outputs: (B, 2), labels: (B, 2)
            dists = torch.norm(outputs - labels, p=2, dim=1)
            distances.extend(dists.cpu().numpy())

    distances = np.array(distances)
    print(f"\\n--- Localization Accuracy Statistics (Euclidean Distance) ---")
    print(f"Min: {np.min(distances):.4f}")
    print(f"Max: {np.max(distances):.4f}")
    print(f"Mean: {np.mean(distances):.4f}")
    print(f"Std Dev: {np.std(distances):.4f}")
    print("-----------------------------------------------------------")

def visualize(model, test_loader, load_path, num_samples=4):
    model.load_state_dict(torch.load(load_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    # Denormalization for visualization
    inv_normalize = torchvision.transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    output_directory = os.path.dirname(load_path)
    base_filename = os.path.splitext(os.path.basename(load_path))[0]

    print(f"Visualizing {num_samples} samples...")
    with torch.no_grad():
        count = 0
        # Use batch_size 1 from loader for simplicity
        for images, labels, img_names in test_loader:
            if count >= num_samples: break
            
            # Since batch size is 1, just get the first item
            image_dev = images.to(DEVICE)
            output = model(image_dev).cpu()[0] # Get 0-th prediction
            image_vis = images[0]
            label = labels[0]
            img_name = img_names[0]

            img = inv_normalize(image_vis)
            img = np.clip(img.permute(1, 2, 0).numpy(), 0, 1)

            gt = label.numpy()
            pred = output.numpy()

            plt.figure()
            plt.imshow(img)
            plt.scatter(gt[0], gt[1], c='green', marker='o', label='Ground Truth')
            plt.scatter(pred[0], pred[1], c='red', marker='x', label='Prediction')
            plt.legend()
            plt.title(f"Image: {img_name}")
            
            new_filename = f"vis_{base_filename}_{count}.png"
            out_file = os.path.join(output_directory, new_filename)
            
            plt.savefig(out_file)
            plt.close()
            print(f"Saved visualization to {out_file}")
            count += 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=['snoutnet', 'alexnet', 'vgg'])
    parser.add_argument('--mode', type=str, required=True, choices=['train_no_aug', 'train_aug', 'test', 'visualize'])
    parser.add_argument('--weights', type=str, default='model.pth', help='Path to save/load weights')
    args = parser.parse_args()

    augment = (args.mode == 'train_aug')

    # Set higher num_workers and pin_memory
    dataloader_args = {
        'num_workers': 6,
        'pin_memory': True
    } if DEVICE.type == 'cuda' else {}

    # Datasets
    if args.mode.startswith('train'):
        train_dataset = PetNoseDataset(IMG_DIR, TRAIN_LABELS, augment=augment)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, **dataloader_args)
        # Test set for validation during training (no augmentation)
        test_dataset = PetNoseDataset(IMG_DIR, TEST_LABELS, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, **dataloader_args)

        model = get_model(args.model)
        train(model, train_loader, test_loader, EPOCHS, LR, args.weights)

    elif args.mode == 'test':
        test_dataset = PetNoseDataset(IMG_DIR, TEST_LABELS, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        model = get_model(args.model)
        test(model, test_loader, args.weights)

    elif args.mode == 'visualize':
        test_dataset = PetNoseDataset(IMG_DIR, TEST_LABELS, augment=False)
        # Use batch size 1 for easier visualization loop
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0)
        model = get_model(args.model)
        visualize(model, test_loader, args.weights)

if __name__ == '__main__':
    main()
