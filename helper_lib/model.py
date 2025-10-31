import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18



# ---- 1. Fully Connected Neural Network ----
class FCNN(nn.Module):
    def __init__(self, input_size=32*32*3, num_classes=10):
        super(FCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# ---- 2. Simple CNN ----
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # Conv2D layer 1
        # Input: 3x64x64 → Output: 16x64x64
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        # MaxPooling layer 1
        # 16x64x64 → 16x32x32
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)       
        # Conv2D layer 2
        # 16x32x32 → 32x32x32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        # MaxPooling layer 2
        # 32x32x32 → 32x16x16
        # Flatten: 32 * 16 * 16 = 8192
        self.fc1 = nn.Linear(32 * 16 * 16, 100)  # Fully connected layer (100 units)
        self.fc2 = nn.Linear(100, 10)            # Output layer (10 classes)

    def forward(self, x):
        # Conv1 + ReLU + Pool
        x = self.pool(F.relu(self.conv1(x)))
        # Conv2 + ReLU + Pool
        x = self.pool(F.relu(self.conv2(x)))
        # Flatten
        x = x.view(-1, 32 * 16 * 16)
        # FC1 + ReLU
        x = F.relu(self.fc1(x))
        # FC2 (output logits)
        x = self.fc2(x)
        return x


# ---- 3. Enhanced CNN  ----
class EnhancedCNN(nn.Module):
    def __init__(self):
        super(EnhancedCNN, self).__init__()
        # Convolutional Layer 1 with BatchNorm
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)  # Batch Normalization after Conv1
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolutional Layer 2 with BatchNorm
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)  # Batch Normalization after Conv2

        # Third convolutional layer
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # Output channels = 64
        self.bn3 = nn.BatchNorm2d(64)  # Batch Normalization after Conv3

        # Fourth convolutional layer
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # Output channels = 128
        self.bn4 = nn.BatchNorm2d(128)  # Batch Normalization after Conv4

        # Fully connected layers with Dropout
        self.fc1 = nn.Linear(128 * 2 * 2, 128)
        self.dropout = nn.Dropout(0.5)  # Dropout with 50% probability
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # First convolutional layer
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Second convolutional layer
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Third convolutional layer
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Fourth convolutional layer
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # Conv -> BatchNorm -> ReLU -> Pool

        # Flatten the feature map
        x = x.view(-1, 128 * 2 * 2)

        # Fully connected layer 1 with Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # Fully connected layer 2 (output)
        x = self.fc2(x)
        return x

# -------- Variational Encoder --------
class VariationalEncoder(nn.Module):
    def __init__(self, latent_dim=2):
        super(VariationalEncoder, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.flatten(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar   

# -------- Decoder --------
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(2, 128 * 4 * 4)
        self.convtrans1 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convtrans2 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convtrans3 = nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 4, 4)
        x = F.relu(self.convtrans1(x))
        x = F.relu(self.convtrans2(x))
        x = torch.sigmoid(self.convtrans3(x))
        return x

# -------- VAE Wrapper --------
class VAE(nn.Module):
    def __init__(self, encoder, decoder, beta=1.0):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar


# GAN for 28x28
class GANGenerator28(nn.Module):
    
    def __init__(self, nz=100):
        super().__init__()
        self.nz = nz
        self.fc = nn.Linear(nz, 7*7*128)
        self.net = nn.Sequential(
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, z):
        if z.dim() == 2:  # (B, nz) -> (B, nz,1,1)
            z = z.view(z.size(0), z.size(1), 1, 1)
        x = self.fc(z.view(z.size(0), -1))                # (B, 7*7*128)
        x = x.view(z.size(0), 128, 7, 7)                  # (B,128,7,7)
        x = self.net(x)                                   # (B,1,28,28)
        return x


class GANDiscriminator28(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Linear(128*7*7, 1)

    def forward(self, x):
        h = self.net(x)                     # (B,128,7,7)
        h = h.view(h.size(0), -1)           # (B, 128*7*7)
        logit = self.head(h)                # (B,1)
        return logit


# ---- 5. Factory Function ----
def get_model(model_name):
    """
    Return the appropriate model based on name: 'FCNN', 'CNN', 'EnhancedCNN', 'VAE'.
    """
    if model_name == "FCNN":
        model = FCNN()
    elif model_name == "CNN":
        model = CNN()
    elif model_name == "EnhancedCNN":
        model = EnhancedCNN()
    elif model_name == "VAE":
        model = VAE()
    elif model_name == "GAN":
        generator = GANGenerator28()
        discriminator = GANDiscriminator28()
        return generator, discriminator
    else:
        raise ValueError(f"Unknown model_name '{model_name}'. Choose from: FCNN, CNN, EnhancedCNN, VAE, GAN.")
    return model
