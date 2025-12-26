
import os
import csv
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import CSVLogger

# Import frozen models
from src.models.hybrid import ResearchHybridModel
from src.models.classical import ClassicalControlModel
from src.data.universal import UniversalMedMNISTDataModule

# --- SUBCLASSES FOR DYNAMIC NUM_CLASSES ---

class ExploratoryHybrid(ResearchHybridModel):
    def __init__(self, num_classes, learning_rate=1e-4):
        # Initialize frozen parent
        super().__init__(learning_rate)
        # Dynamic Override: Replace Final Layer
        # Frozen model has Linear(4, 2). We change to Linear(4, num_classes)
        self.classifier_head = nn.Linear(4, num_classes)
        self.num_classes = num_classes

    def training_step(self, batch, batch_idx):
        images, labels = batch
        # MedMNIST returns (N, 1), CrossEntropyLoss needs (N,)
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss
    
    def test_step(self, batch, batch_idx):
        images, labels = batch
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

class ExploratoryClassical(ClassicalControlModel):
    def __init__(self, num_classes, learning_rate=1e-4):
        super().__init__(learning_rate)
        # Dynamic Override
        self.classifier_head = nn.Linear(4, num_classes)
        self.num_classes = num_classes

    def training_step(self, batch, batch_idx):
        images, labels = batch
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss
    
    def test_step(self, batch, batch_idx):
        images, labels = batch
        labels = labels.squeeze().long()
        logits = self(images)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

# --- BENCHMARK RUNNER ---

def run_task(data_flag):
    print(f"\n=== Running Task: {data_flag} ===")
    
    # 1. Data Setup
    # Force single worker to avoid spawn issues in script
    dm = UniversalMedMNISTDataModule(data_flag, batch_size=32)
    dm.setup()
    
    num_classes = dm.n_classes
    print(f"Detected {num_classes} classes.")
    
    results = {}
    
    # Define Configurations
    configs = [
        ("Classical", ExploratoryClassical),
        ("Hybrid", ExploratoryHybrid)
    ]
    
    for name, ModelClass in configs:
        print(f"--> Training {name} Model...")
        pl.seed_everything(42) # Fixed seed as per protocol
        
        model = ModelClass(num_classes=num_classes)
        
        logger = CSVLogger("results/exploratory", name=f"{data_flag}_{name}")
        
        # Protocol: Same epochs as campaign (50) with EarlyStopping
        trainer = pl.Trainer(
            max_epochs=50,
            accelerator="auto",
            devices=1,
            fast_dev_run=False,
            logger=logger,
            enable_checkpointing=False,
            callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min")]
        )
        
        trainer.fit(model, datamodule=dm)
        res = trainer.test(model, datamodule=dm, verbose=False) # Returns list of dicts
        
        acc = res[0]['test_acc']
        print(f"    {name} Test Acc: {acc:.4f}")
        results[name] = acc
        
    return results

def main():
    tasks = ["pneumoniamnist", "pathmnist", "organamnist"]
    
    final_records = []
    
    for task in tasks:
        try:
            res = run_task(task)
            delta = res["Hybrid"] - res["Classical"]
            
            print(f"RESULT [{task}]: Hybrid={res['Hybrid']:.4f}, Classical={res['Classical']:.4f}, Delta={delta:.4f}")
            
            final_records.append({
                "dataset": task,
                "classical_acc": res["Classical"],
                "hybrid_acc": res["Hybrid"],
                "delta": delta
            })
            
        except Exception as e:
            print(f"FAILED TASK {task}: {e}")
            import traceback
            traceback.print_exc()

    # Save to CSV
    csv_path = "exploratory_multitask_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "classical_acc", "hybrid_acc", "delta"])
        writer.writeheader()
        writer.writerows(final_records)
        
    print(f"\nBenchmark Complete. Results saved to {csv_path}")

if __name__ == "__main__":
    main()
