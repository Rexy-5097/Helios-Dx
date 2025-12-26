
import os
import json
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from src.data.ingest import PneumoniaDataModule
from src.models.hybrid import ResearchHybridModel
from src.models.classical import ClassicalControlModel

# Configuration
regimes = [25, 50, 100]
seeds = [42, 43, 44]
models = {
    "Hybrid": ResearchHybridModel,
    "Classical": ClassicalControlModel
}

def run_experiment(model_class, n_samples, seed, model_name):
    # 1. Seed Everything
    pl.seed_everything(seed)
    
    # 2. Prepare Data (Subset)
    datamodule = PneumoniaDataModule(batch_size=16, num_workers=0)
    datamodule.prepare_data()
    datamodule.setup()
    
    # Subset logic: We must subset the TRAINING set only
    # PneumoniaDataModule.train_dataset is a TensorDataset w/ tensors on CPU likely (from torch.load)
    # len(train_dataset) depends on MedMNIST config (pneumoniamnist train is ~4700 images)
    
    full_train_dataset = datamodule.train_dataset
    total_samples = len(full_train_dataset)
    
    # Use generator seeded by experiment seed for reproducibility
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_samples, generator=g)[:n_samples]
    
    subset_train = torch.utils.data.Subset(full_train_dataset, indices)
    
    # FIX: Pass DataLoader explicitly to fit() to avoid re-setup overwriting train_dataset
    train_loader = torch.utils.data.DataLoader(
        subset_train, 
        batch_size=16, 
        shuffle=True, 
        num_workers=0
    )
    
    print(f"ABLATION: Running {model_name} | N={n_samples} | Seed={seed} | Train Size={len(subset_train)}")

    # 3. Initialize Model
    model = model_class()
    
    # 4. Trainer
    logger = CSVLogger("logs/ablation", name=f"{model_name}_N{n_samples}_S{seed}")
    
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices=1,
        fast_dev_run=False,
        logger=logger,
        enable_checkpointing=False, 
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, mode="min")]
    )
    
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=datamodule.val_dataloader())
    
    # Test
    res = trainer.test(model, datamodule, verbose=False)
    # res is list of dicts [{'test_loss': X, 'test_acc': Y}]
    return res[0]

import gc

# ... (imports)

def main():
    results = []
    results_file = "results/ablation_results.json"
    
    # Load existing if any (resuming logic)
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results = json.load(f)
            print(f"RESUMING: Found {len(results)} existing results.")
        except:
            pass

    for n in regimes:
        for name, cls in models.items():
            for s in seeds:
                # Check if done
                if any(r["model"] == name and r["n_samples"] == n and r["seed"] == s for r in results):
                    print(f"SKIP: {name} N={n} S={s} already done.")
                    continue

                try:
                    metrics = run_experiment(cls, n, s, name)
                    record = {
                        "model": name,
                        "n_samples": n,
                        "seed": s,
                        "test_acc": metrics["test_acc"],
                        "test_loss": metrics["test_loss"]
                    }
                    results.append(record)
                    print(f"RESULT: {record}")
                    
                    # Incremental Save
                    os.makedirs("results", exist_ok=True)
                    with open(results_file, "w") as f:
                        json.dump(results, f, indent=4)
                        
                except Exception as e:
                    print(f"FAIL: {name} N={n} S={s} Error: {e}")
                
                # Cleanup
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    
    print("\n--- ABLATION SUMMARY ---")
    # Simple aggregation
    for n in regimes:
        print(f"\nRegime N={n}:")
        for name in models.keys():
            subset = [r for r in results if r["model"] == name and r["n_samples"] == n]
            accs = [r["test_acc"] for r in subset]
            if accs:
                mean_acc = np.mean(accs)
                std_acc = np.std(accs)
                print(f"  {name}: {mean_acc:.4f} ± {std_acc:.4f}")

if __name__ == "__main__":
    main()
