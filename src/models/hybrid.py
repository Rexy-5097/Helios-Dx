
import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import pennylane as qml
import pytorch_lightning as pl

# Define Quantum Device (CPU)
# Constraint: 4 qubits
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Encoding: Angle Embedding
    # inputs shape: (batch_size, n_qubits) ideally, but here (n_qubits) per sample handled by TorchLayer
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    
    # Variational Layer: BasicEntanglerLayers
    # depth=2
    qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
    
    # Measurement: Expectation of PauliZ on all qubits
    return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]

class ResearchHybridModel(pl.LightningModule):
    def __init__(self, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        # 1. Initialize ConvNeXt Backbone
        # Weights="DEFAULT" corresponds to the best available weights
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        
        # 2. Freeze ALL ConvNeXt backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Replace the original classifier with Identity to get features
        # ConvNeXt Tiny output before classifier is (N, 768) flattened?
        # The .classifier is a Sequential(LayerNorm2d, Flatten, Linear(768, 1000)) typically.
        # Actually convnext source: classifier = Sequential(LayerNorm2d((768,), eps=1e-6), Flatten(1), Linear(768, num_classes))
        # We want the features before the final Linear.
        # We can just keep the LayerNorm and Flatten, and replace the Linear.
        # Or better: replace the whole classifier with Identity, but then we might get (N, 768, 1, 1).
        # Let's see: convnext.features gives (N, 768, 7, 7) or similar.
        # Then avgpool -> (N, 768, 1, 1).
        # Then classifier.
        # Let's inspect standard forward:
        # x = self.features(x)
        # x = self.avgpool(x)
        # x = self.classifier(x)
        
        # If we replace classifier with Identity: output of avgpool is (N, 768, 1, 1) usually.
        # Wait, convnext torchvision implementation:
        # classifier[2] is the Linear.
        # Let's just remove the Identity replacement strategy and build on top of features+avgpool or hijack the classifier.
        
        # Spec says: "Replace the ConvNeXt classifier with nn.Identity()"
        self.backbone.classifier = nn.Identity()
        
        # 3. Bottleneck: Linear(768 -> 4) + Tanh
        # Input to classifier in original model (after avgpool) is (N, 768) if Flatten is part of classifier?
        # In torchvision ConvNeXt:
        # classifier = Sequential(norm, flatten, linear).
        # If we replace classifier with Identity, we get (N, 768, 1, 1) or similar from avgpool?
        # Actually, let's verify ConvNeXt structure.
        # It's usually features -> avgpool -> classifier.
        # If classifier is Identity, we get output of avgpool.
        # We'll need to Flatten manually if avgpool doesn't.
        # Torchvision efficientnet/convnext use AdaptiveAvgPool2d((1, 1)). Output (N, C, 1, 1).
        
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 4),
            nn.Tanh()
        )
        
        # 4. Quantum Layer
        # 4 inputs, 4 outputs (expectations).
        # BasicEntanglerLayers takes weights of shape (depth, n_qubits).
        # qml.qnn.TorchLayer manages weights.
        weight_shapes = {"weights": (2, n_qubits)} # depth=2
        self.quantum_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        
        # 5. Classifier: Linear(4 -> 2)
        self.classifier_head = nn.Linear(4, 2)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        # 1. Run ConvNeXt Backbone
        # Since classifier is Identity, this returns features
        features = self.backbone(x) 
        
        # 2. Apply bottleneck
        # Features might be (N, 768, 1, 1) or (N, 768). Flatten deals with it.
        encoded = self.bottleneck(features) # (N, 4)
        
        # 3. Move data to CPU for quantum layer (Crucial for simulation)
        # Note: TorchLayer usually handles device movement if configured, but explicit is safer for hybrid.
        # Actually, quantum_circuit is on "default.qubit" (CPU).
        # Inputs to TorchLayer must be on same device as the model parameters if TorchLayer is a Module.
        # However, the qnode runs on CPU.
        # If the input tensor is on GPU, PennyLane Torch interface might complain or handle it.
        # Spec says: "Move data to CPU for quantum layer".
        
        encoded_cpu = encoded.cpu()
        
        # 4. Apply quantum layer
        # TorchLayer expects inputs.
        q_out_cpu = self.quantum_layer(encoded_cpu)
        
        # 5. Move output back to model device
        q_out = q_out_cpu.to(self.device)
        
        # 6. Apply classifier
        logits = self.classifier_head(q_out)
        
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
