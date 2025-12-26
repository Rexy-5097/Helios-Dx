
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import pennylane as qml

# Import Data Logic
from src.data.universal import UniversalMedMNISTDataModule

# --- HEAD MODULES ---

class HeadHybrid(pl.LightningModule):
    def __init__(self, num_classes, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        # 1. Bottleneck (Input is already 768 features from frozen backbone)
        self.bottleneck = nn.Sequential(
            nn.Flatten(), # Ensure shape
            nn.Linear(768, 4),
            nn.Tanh()
        )
        
        # 2. Quantum Layer (Same as ResearchHybridModel)
        n_qubits = 4
        dev = qml.device("default.qubit", wires=n_qubits)
        @qml.qnode(dev, interface="torch")
        def quantum_circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
            
        weight_shapes = {"weights": (2, n_qubits)}
        self.quantum_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        
        # 3. Classifier
        self.classifier_head = nn.Linear(4, num_classes)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        # x is (N, 768) features
        encoded = self.bottleneck(x)
        encoded_cpu = encoded.cpu()
        q_out_cpu = self.quantum_layer(encoded_cpu)
        q_out = q_out_cpu.to(self.device)
        logits = self.classifier_head(q_out)
        return logits

    def training_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss
    
    def test_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)


class HeadClassical(pl.LightningModule):
    def __init__(self, num_classes, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        # 1. Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 4),
            nn.Tanh()
        )
        
        # 2. Classical Layer (Same as ClassicalControlModel)
        self.classical_layer = nn.Sequential(
            nn.Linear(4, 4),
            nn.Tanh()
        )
        
        # 3. Classifier
        self.classifier_head = nn.Linear(4, num_classes)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        encoded = self.bottleneck(x)
        control_out = self.classical_layer(encoded)
        logits = self.classifier_head(control_out)
        return logits

    def training_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss

    def test_step(self, batch, batch_idx):
        features, labels = batch
        labels = labels.squeeze().long()
        logits = self(features)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)

# --- CACHING LOGIC ---

def cache_features(dm, device):
    print("--- Caching Features from Frozen ConvNeXt ---")
    backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    backbone.classifier = nn.Identity() # Return features
    backbone.to(device)
    backbone.eval()
    
    datasets = {}
    
    for split, loader in [("train", dm.train_dataloader()), ("val", dm.val_dataloader()), ("test", dm.test_dataloader())]:
        print(f"Processing {split}...")
        all_feats = []
        all_labels = []
        
        with torch.no_grad():
            for imgs, lbls in loader:
                imgs = imgs.to(device)
                feats = backbone(imgs).cpu() # (N, 768, 1, 1) usually
                feats = torch.flatten(feats, 1) # (N, 768)
                all_feats.append(feats)
                all_labels.append(lbls)
                
        datasets[split] = TensorDataset(torch.cat(all_feats), torch.cat(all_labels))
        
    return datasets

class FeatureDataModule(pl.LightningDataModule):
    def __init__(self, datasets, batch_size=32):
        super().__init__()
        self.train_ds = datasets["train"]
        self.val_ds = datasets["val"]
        self.test_ds = datasets["test"]
        self.batch_size = batch_size
        
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)
    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False)
    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False)

# --- RUNNER ---

def run_task(data_flag):
    print(f"\n=== Optimizing Task: {data_flag} ===")
    
    # 1. Setup Data
    try:
        dm_raw = UniversalMedMNISTDataModule(data_flag, batch_size=64) # Bigger batch for caching
        dm_raw.setup() # Downloads data
    except Exception as e:
        print(f"Data setup failed: {e}")
        return None

    # 2. Extract Features
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cached_datasets = cache_features(dm_raw, device)
    
    dm_optim = FeatureDataModule(cached_datasets, batch_size=32)
    num_classes = dm_raw.n_classes
    print(f"Detected {num_classes} classes. Features cached.")
    
    results = {}
    
    # 3. Train Heads
    configs = [("Classical", HeadClassical), ("Hybrid", HeadHybrid)]
    
    for name, ModelClass in configs:
        print(f"--> Training {name} Head...")
        pl.seed_everything(42)
        
        model = ModelClass(num_classes=num_classes)
        logger = CSVLogger("results/exploratory_opt", name=f"{data_flag}_{name}")
        
        trainer = pl.Trainer(
            max_epochs=50,
            accelerator="auto",
            devices=1,
            logger=logger,
            enable_checkpointing=False,
            callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min")]
        )
        
        trainer.fit(model, datamodule=dm_optim)
        res = trainer.test(model, datamodule=dm_optim, verbose=False)
        results[name] = res[0]['test_acc']
        print(f"    {name} Test Acc: {results[name]:.4f}")
        
    return results

def main():
    tasks = ["pneumoniamnist", "pathmnist", "organamnist"]
    final_records = []
    
    for task in tasks:
        res = run_task(task)
        if res:
            delta = res["Hybrid"] - res["Classical"]
            print(f"RESULT [{task}]: Hybrid={res['Hybrid']:.4f}, Classical={res['Classical']:.4f}, Delta={delta:.4f}")
            final_records.append({
                "dataset": task,
                "classical_acc": res["Classical"],
                "hybrid_acc": res["Hybrid"],
                "delta": delta
            })
            
    # Save CSV
    csv_path = "exploratory_multitask_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "classical_acc", "hybrid_acc", "delta"])
        writer.writeheader()
        writer.writerows(final_records)
    print(f"\nOptimized Benchmark Complete. Saved to {csv_path}")

if __name__ == "__main__":
    main()
