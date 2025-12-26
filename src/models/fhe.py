
import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import pytorch_lightning as pl

class SquareActivation(nn.Module):
    """
    Polynomial activation (x^2) for FHE efficiency.
    Concrete-ML handles polynomials famously fast compared to Tanh/ReLU LUTs.
    """
    def forward(self, x):
        return x * x

class PrivacyNativeModel(pl.LightningModule):
    """
    Architecture optimized for homomorphic encryption.
    Replaces cryptographic bottlenecks (Tanh) with arithmetic bottlenecks (Square).
    """
    def __init__(self, num_classes=2, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        # 1. Backbone (Frozen, executed in Plaintext on Client)
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.classifier = nn.Identity()
        
        # 2. Bottleneck (The FHE Entrance)
        # Using Square activation to minimize PBS (Programmable Bootstrapping) usage in Concrete
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 8), # increased to 8 dims as per Phase 2 spec
            SquareActivation()
        )
        
        # 3. Secure Head (Executed in FHE on Server)
        # This part will be compiled by Concrete-ML
        self.fhe_circuit = nn.Sequential(
            nn.Linear(8, 8),
            SquareActivation(),
            nn.Linear(8, num_classes)
        )
        
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        # Client Side (Plaintext)
        features = self.backbone(x) # (N, 768)
        
        # Encryption Boundary could be here or after bottleneck.
        # Design choice: Client encodes to 8 dims, encrypts 8 dims.
        # Server runs fhe_circuit on 8 encrypted dims.
        
        encoded = self.bottleneck(features) #(N, 8)
        
        # Server Side (Simulated FHE in Forward Pass)
        logits = self.fhe_circuit(encoded)
        
        return logits

    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
