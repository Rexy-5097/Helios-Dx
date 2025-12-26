
import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from src.data.ingest import PneumoniaDataModule
from src.models.hybrid import ResearchHybridModel

def main():
    # 1. Reproducibility
    pl.seed_everything(42)

    # 2. DataModule
    datamodule = PneumoniaDataModule(batch_size=16, num_workers=0)

    # 3. Model
    model = ResearchHybridModel()

    # 4. Checkpoints Directory
    os.makedirs("checkpoints", exist_ok=True)

    # 5. Checkpoint Callback
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best_model",
        dirpath="checkpoints"
    )

    # 6. Trainer Configuration
    # fast_dev_run=True means:
    # - Run 1 batch of train, val, and test to find bugs.
    # - Disables tuner, logging, checkpointing (mostly).
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="auto",
        devices=1,
        fast_dev_run=False,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=1,
        callbacks=[checkpoint_callback]
    )

    # 7. Execution
    print("-" * 40)
    print("SMOKE TEST: STARTING TRAINING FIT")
    print("-" * 40)
    
    trainer.fit(model, datamodule)

    print("-" * 40)
    print("SMOKE TEST: STARTING TESTING")
    print("-" * 40)
    
    trainer.test(model, datamodule)
    
    print("-" * 40)
    print("SMOKE TEST: COMPLETED")
    print("-" * 40)

if __name__ == "__main__":
    main()
