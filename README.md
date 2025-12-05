# Pet Nose Localization with Deep Learning

A PyTorch implementation for keypoint detection (nose localization) on pet images using custom and pretrained CNN architectures.

## Features

- **Custom SnoutNet Architecture**: Lightweight CNN designed for keypoint regression
- **Transfer Learning**: Fine-tuned AlexNet and VGG16 for nose localization
- **Data Augmentation**: Horizontal flipping and color jittering
- **Ensemble Methods**: Combine predictions from multiple models
- **Visualization Tools**: Generate predictions with ground truth overlays

## Models

1. **SnoutNet**: Custom 3-layer CNN with 2 fully connected layers
2. **AlexNet**: Fine-tuned pretrained AlexNet
3. **VGG16**: Fine-tuned pretrained VGG16
4. **Ensemble**: Average predictions from all three models

## Dataset

Oxford-IIIT Pet Dataset with nose coordinate annotations.

## Usage

### Training

```bash
# Train SnoutNet without augmentation
python train.py --model snoutnet --mode train_no_aug --weights best_snet_no_aug/snoutnet_noaug.pth

# Train SnoutNet with augmentation
python train.py --model snoutnet --mode train_aug --weights best_snet_aug/snoutnet_aug.pth

# Train AlexNet
python train.py --model alexnet --mode train_aug --weights best_alex_aug/alexnet_aug.pth

# Train VGG16
python train.py --model vgg --mode train_aug --weights best_vgg_aug/vgg_aug.pth
```

### Testing

```bash
python train.py --model snoutnet --mode test --weights best_snet_aug/snoutnet_aug.pth
```

### Visualization

```bash
python train.py --model snoutnet --mode visualize --weights best_snet_aug/snoutnet_aug.pth
```

### Ensemble

```bash
python ensemble.py --mode test --s_w best_snet_aug/snoutnet_aug.pth --a_w best_alex_aug/alexnet_aug.pth --v_w best_vgg_aug/vgg_aug.pth
```

## Requirements

- PyTorch >= 1.12
- torchvision
- matplotlib
- numpy
- tqdm

