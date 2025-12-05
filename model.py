import torch
import torch.nn as nn

class SnoutNet(nn.Module):
    def __init__(self):
        super(SnoutNet, self).__init__()

        # Conv1: Input 227x227x3 -> Output 57x57x64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Conv2: Input 57x57x64 -> Output 15x15x128
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=4, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # Conv3: Input 15x15x128 -> Output 4x4x256
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=4, padding=0)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # Fully Connected Layers
        self.fc1 = nn.Linear(4 * 4 * 256, 4096)
        self.relu_fc1 = nn.ReLU(inplace=True)

        self.fc2 = nn.Linear(4096, 1024)
        self.relu_fc2 = nn.ReLU(inplace=True)

        self.fc3 = nn.Linear(1024, 2) # Output: u, v

    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # Block 2
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # Block 3
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classifier
        x = self.fc1(x)
        x = self.relu_fc1(x)

        x = self.fc2(x)
        x = self.relu_fc2(x)

        x = self.fc3(x)
        return x

if __name__ == '__main__':
    # Model Verification
    model = SnoutNet()
    dummy_input = torch.randn(1, 3, 227, 227)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (1, 2), "Output shape mismatch!"
    print("SnoutNet verification successful.")
