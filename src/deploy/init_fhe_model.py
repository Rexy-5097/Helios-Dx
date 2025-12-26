
import os
import torch
from src.models.fhe import PrivacyNativeModel

def init_and_save():
    print("Initializing PrivacyNativeModel (Untrained)...")
    # Initialize model
    model = PrivacyNativeModel(num_classes=2)
    
    # Create checkpoints dir
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = "checkpoints/fhe_native.ckpt"
    
    # Save using Lightning's save_checkpoint (or just torch.save if loading manually, 
    # but LightningModule.load_from_checkpoint expects a specific dict structure)
    # Since we are not using a Trainer, we manually construct a lightning-compatible dict
    # or just use the trainer to save it once? No, simpler to mock it.
    
    # Actually, pl.LightningModule.load_from_checkpoint expects a checkpoint with "state_dict" key.
    
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": model.hparams,
        "global_step": 0,
        "epoch": 0,
        "pytorch-lightning_version": "2.0.0", # Dummy version to satisfy loader
    }
    
    torch.save(checkpoint, ckpt_path)
    print(f"Saved dummy checkpoint to {ckpt_path}")

if __name__ == "__main__":
    init_and_save()
