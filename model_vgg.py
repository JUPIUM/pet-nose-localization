import torch.nn as nn
import torchvision.models as models

def get_vgg_snout():
    model = models.vgg16(weights='DEFAULT')
    # Replace the last fully connected layer (classifier[6]) for regression
    # Original is Linear(in_features=4096, out_features=1000)
    model.classifier[6] = nn.Linear(4096, 2)
    return model
