
import pennylane as qml
import torch
import torch.nn as nn
import numpy as np

class NoisyQuantumLayer(nn.Module):
    def __init__(self, n_qubits=4, n_layers=2, noise_prob=0.0):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.noise_prob = noise_prob
        
        # Define Device (Mixed State Simulator for Noise)
        self.dev = qml.device("default.mixed", wires=n_qubits)
        
        # Random initial weights for the variational circuit
        # Using StrongEntanglingLayers shape: (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        
        # Define QNode
        @qml.qnode(self.dev, interface="torch")
        def circuit(inputs, weights):
            # Encoding
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            
            # Variational Layers with Noise Injection
            for i in range(n_layers):
                qml.templates.StronglyEntanglingLayers(weights[i:i+1], wires=range(n_qubits))
                
                # Apply Depolarizing Noise after each layer's operations
                if noise_prob > 0.0:
                    for w in range(n_qubits):
                        qml.DepolarizingChannel(noise_prob, wires=w)
            
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        
        self.qnode = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x):
        return self.qnode(x)

    def set_noise(self, noise_prob):
        """Update noise probability dynamic reconstruction of QNode might be needed 
           or passing it as argument if possible. 
           TorchLayer wraps the QNode, so changing a global/closure variable is tricky.
           
           Better approach: Re-init the qnode if noise changes OR pass noise as an input?
           Standard TorchLayer doesn't easily accept non-trainable args that aren't inputs.
           
           Solution for Sweep: We will instantiate a NEW NoisyQuantumLayer for each noise level
           sharing the same weights (via load_state_dict).
        """
        pass
