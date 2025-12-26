
import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from torchvision import transforms
from PIL import Image
import medmnist
from medmnist import INFO

class PneumoniaDataModule(pl.LightningDataModule):
    def __init__(self, data_dir: str = "data", batch_size: int = 32, num_workers: int = 0):
        super().__init__()
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.flag = "pneumoniamnist"
        
        # Define deterministic transforms
        # Note: medmnist images are typically 28x28 grayscale.
        # We need 224x224 RGB.
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def prepare_data(self):
        # download data to raw_dir
        if not os.path.exists(self.raw_dir):
            os.makedirs(self.raw_dir)
        
        # medmnist download handles checking if file exists usually, but we call it to be sure
        info = INFO[self.flag]
        DataClass = getattr(medmnist, info['python_class'])
        DataClass(split='train', download=True, root=self.raw_dir)
        DataClass(split='val', download=True, root=self.raw_dir)
        DataClass(split='test', download=True, root=self.raw_dir)

    def setup(self, stage=None):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        train_path = os.path.join(self.processed_dir, "train.pt")
        val_path = os.path.join(self.processed_dir, "val.pt")
        test_path = os.path.join(self.processed_dir, "test.pt")

        # Check if cached data exists
        if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
            print("Loading cached data from data/processed...")
            self.train_dataset = torch.load(train_path, weights_only=False)
            self.val_dataset = torch.load(val_path, weights_only=False)
            self.test_dataset = torch.load(test_path, weights_only=False)
        else:
            print("Processing data and creating cache...")
            info = INFO[self.flag]
            DataClass = getattr(medmnist, info['python_class'])

            # Load raw data using medmnist class
            # We don't apply transform here yet because we want to batch process or process individually then cache tensors.
            # Actually, to cache, we should process all images and save the TensorDataset.
            
            raw_train = DataClass(split='train', download=False, root=self.raw_dir)
            raw_val = DataClass(split='val', download=False, root=self.raw_dir)
            raw_test = DataClass(split='test', download=False, root=self.raw_dir)

            self.train_dataset = self._process_and_create_dataset(raw_train)
            self.val_dataset = self._process_and_create_dataset(raw_val)
            self.test_dataset = self._process_and_create_dataset(raw_test)

            # Save to cache
            torch.save(self.train_dataset, train_path)
            torch.save(self.val_dataset, val_path)
            torch.save(self.test_dataset, test_path)

    def _process_and_create_dataset(self, medmnist_dataset):
        # medmnist_dataset.imgs is a numpy array (N, 28, 28) or similar
        # medmnist_dataset.labels is (N, 1)
        
        imgs = medmnist_dataset.imgs
        labels = medmnist_dataset.labels
        
        processed_imgs = []
        
        for i in range(len(imgs)):
            img_arr = imgs[i]
            # Convert to PIL Image
            img_pil = Image.fromarray(img_arr, mode='L') # Grayscale mode 'L'
            
            # Apply transforms
            img_tensor = self.transform(img_pil)
            processed_imgs.append(img_tensor)
        
        # Stack into a single tensor
        data_tensor = torch.stack(processed_imgs)
        label_tensor = torch.tensor(labels, dtype=torch.long).squeeze() 
        # squeeze() to make it 1D if needed, standard CrossEntropy expects class indices
        # But wait, let's keep it consistent. Standard TensorDataset keeps dims.
        # But CrossEntropyLoss usually expects target as (N). 
        # medmnist labels are (N, 1). 
        
        return TensorDataset(data_tensor, label_tensor)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
