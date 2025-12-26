
import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import pytorch_lightning as pl

class ClassicalControlModel(pl.LightningModule):
    def __init__(self, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        # 1. Initialize ConvNeXt Backbone
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        
        # 2. Freeze ALL ConvNeXt backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Replace classifier with Identity
        self.backbone.classifier = nn.Identity()
        
        # 3. Bottleneck: Linear(768 -> 4) + Tanh
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 4),
            nn.Tanh()
        )
        
        # 4. Classical Control Layer
        # "NO quantum layer. Classical Linear(4 -> 4) + Tanh instead"
        self.classical_layer = nn.Sequential(
            nn.Linear(4, 4),
            nn.Tanh()
        )
        
        # 5. Classifier: Linear(4 -> 2)
        self.classifier_head = nn.Linear(4, 2)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        features = self.backbone(x) 
        encoded = self.bottleneck(features) # (N, 4)
        
        # Classical layer instead of quantum
        control_out = self.classical_layer(encoded)
        
        logits = self.classifier_head(control_out)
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
    
    def test_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)
