
import os
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import medmnist
from medmnist import INFO, Evaluator

# --- MONKEYPATCH TORCH.LOAD ---
# Fixes "TypeError: load() got an unexpected keyword argument 'weights_only'"
# occurring when libraries (Lightning/MedMNIST) pass this arg to an older torch version
# or inconsistent environment.
_original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' in kwargs:
        del kwargs['weights_only']
    return _original_load(*args, **kwargs)
torch.load = safe_load
# ------------------------------

import pytorch_lightning as pl

# ... monkeypatch ...

class UniversalMedMNISTDataModule(pl.LightningDataModule):
    """
    A universal data loader for MedMNIST datasets.
    Supports: pneumoniamnist, pathmnist, organamnist
    """
    def __init__(self, data_flag, batch_size=32, download=True):
        super().__init__()
        self.data_flag = data_flag
        self.batch_size = batch_size
        self.download = download
        self.info = INFO[data_flag]
        self.n_channels = self.info['n_channels']
        self.n_classes = len(self.info['label'])
        self.task = self.info['task'] # binary-class, multi-class
        
        # Standard Transform as per Helios-Dx Protocol
        # Resize to 224x224 (ConvNeXt requirement)
        # Normalize to [-1, 1]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
            # Handle Grayscale vs RGB
            lambda x: x.convert('RGB'), # Universal RGB conversion
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def setup(self, stage=None):
        DataClass = getattr(medmnist, self.info['python_class'])
        
        # Use a separate data directory for exploratory research to avoid polluting frozen data/raw
        root_dir = os.path.abspath("data/research_universal")
        os.makedirs(root_dir, exist_ok=True)
        
        # Idempotent check (optional but good practice)
        if not hasattr(self, 'train_dataset'):
            self.train_dataset = DataClass(split='train', transform=self.transform, download=self.download, root=root_dir)
            self.val_dataset = DataClass(split='val', transform=self.transform, download=self.download, root=root_dir)
            self.test_dataset = DataClass(split='test', transform=self.transform, download=self.download, root=root_dir)
        
        print(f"Loaded {self.data_flag}: Train={len(self.train_dataset)}, Val={len(self.val_dataset)}, Test={len(self.test_dataset)}")

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
