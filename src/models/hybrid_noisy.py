
import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from src.models.noisy_quantum_layer import NoisyQuantumLayer

class NoisyBase(nn.Module):
    def __init__(self):
        super().__init__()
        # Backbone (Frozen)
        self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.classifier = nn.Identity()
        
        # Bottleneck (Shared)
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 4),
            nn.Tanh()
        )
        
    def extract_features(self, x):
        return self.bottleneck(self.backbone(x))

class ClassicalNoisyModel(NoisyBase):
    def __init__(self, noise_level=0.0):
        super().__init__()
        self.noise_level = noise_level
        
        # Classical "Hidden" Layer (to match VQC parameters)
        # 4 inputs -> 4 outputs. Params: 4*4 + 4 = 20.
        self.hidden = nn.Linear(4, 4)
        self.act = nn.Tanh()
        
        # Head
        self.head = nn.Linear(4, 2)
        
    def forward(self, x):
        features = self.extract_features(x)
        
        # Apply Classical Noise (Weight Jitter) if inference
        # We simulate this by adding noise to the activation or weights.
        # Adding to weights dynamically is expensive/tricky in forward without cloning.
        # Adding to ACTIVATION is formally equivalent to input noise for the next layer.
        # BUT prompt says "Weight noise OR ... NO Gaussian noise in latent space".
        # Let's use Functional Linear with perturbed weights.
        
        if self.noise_level > 0.0 and not self.training:
            # Perturb Hidden Weights
            w_h = self.hidden.weight + torch.randn_like(self.hidden.weight) * self.noise_level
            b_h = self.hidden.bias + torch.randn_like(self.hidden.bias) * self.noise_level
            hidden_out = torch.nn.functional.linear(features, w_h, b_h)
            hidden_out = self.act(hidden_out)
            
            # Perturb Head Weights
            w_head = self.head.weight + torch.randn_like(self.head.weight) * self.noise_level
            b_head = self.head.bias + torch.randn_like(self.head.bias) * self.noise_level
            logits = torch.nn.functional.linear(hidden_out, w_head, b_head)
        else:
            hidden_out = self.act(self.hidden(features))
            logits = self.head(hidden_out)
            
        return logits

class QuantumNoisyModel(NoisyBase):
    def __init__(self, noise_level=0.0):
        super().__init__()
        # Quantum Layer (20-30 params)
        # We instantiate it with the noise_level
        self.vqc = NoisyQuantumLayer(n_qubits=4, n_layers=2, noise_prob=noise_level)
        
        # Head (Post-Processing)
        self.head = nn.Linear(4, 2)
        
    def forward(self, x):
        features = self.extract_features(x)
        
        # Normalize features to [0, pi] for AngleEmbedding
        # Tanh outputs [-1, 1]. Map to [0, pi].
        # (x + 1) * pi / 2
        q_in = (features + 1) * (torch.pi / 2)
        
        q_out = self.vqc(q_in) # Noise is handled inside the QNode
        
        # Since VQC output is expectval PauliZ [-1, 1], we feed to linear.
        logits = self.head(q_out)
        
        return logits
