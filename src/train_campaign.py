
import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from src.data.ingest import PneumoniaDataModule
from src.models.hybrid import ResearchHybridModel

def main():
    # 1. Reproducibility
    pl.seed_everything(42)

    # 2. DataModule
    # Use standard batch size, maybe larger if memory permits, but 16 is safe for M1/simulation
    datamodule = PneumoniaDataModule(batch_size=16, num_workers=0)

    # 3. Model
    model = ResearchHybridModel()

    # 4. Checkpoints & Logs Directory
    campaign_dir = "checkpoints/campaign"
    os.makedirs(campaign_dir, exist_ok=True)
    
    # 5. Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best_campaign_model",
        dirpath=campaign_dir
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=5,
        mode="min",
        verbose=True
    )

    # 6. Logger
    logger = CSVLogger("logs", name="campaign")

    # 7. Trainer Configuration
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices=1,
        fast_dev_run=False, # Production run
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        log_every_n_steps=10
    )

    # 8. Execution
    print("-" * 40)
    print("CAMPAIGN: STARTING FULL TRAINING")
    print("-" * 40)
    
    trainer.fit(model, datamodule)

    print("-" * 40)
    print("CAMPAIGN: STARTING TESTING (BEST MODEL)")
    print("-" * 40)
    
    # Test automatically loads best model from checkpoint_callback
    trainer.test(model, datamodule, ckpt_path="best")
    
    print("-" * 40)
    print("CAMPAIGN: COMPLETED")
    print("-" * 40)

if __name__ == "__main__":
    main()
