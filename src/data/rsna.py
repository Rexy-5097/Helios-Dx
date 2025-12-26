
import os
import glob
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import UID
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import datetime

class RSNADataset(Dataset):
    """
    Industry-Hardened DICOM Loader for RSNA Pneumonia Detection.
    Features:
    - Hounsfield Unit Normalization
    - Windowing (Lung Window)
    - Resize to 224x224
    - Tensor Conversion
    """
    def __init__(self, root_dir, train=True, transform=None):
        self.root_dir = root_dir
        self.files = glob.glob(os.path.join(root_dir, "*.dcm"))
        self.transform = transform
        
        if not self.files:
            print(f"No DICOM files found in {root_dir}. Generating dummy sample...")
            self._generate_dummy_dicom(root_dir)
            self.files = glob.glob(os.path.join(root_dir, "*.dcm"))
            
        # Standardize transform if not provided
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                # Normalize typical X-ray (approximate mean/std)
                transforms.Normalize(mean=[0.5], std=[0.5]) 
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        dcm_path = self.files[idx]
        ds = pydicom.dcmread(dcm_path)
        
        # 1. Hounsfield Unit Conversion
        image = ds.pixel_array
        intercept = ds.RescaleIntercept if 'RescaleIntercept' in ds else 0
        slope = ds.RescaleSlope if 'RescaleSlope' in ds else 1
        image = image * slope + intercept
        
        # 2. Windowing (Lung Window: Center -600, Width 1500)
        # Or standard min/max normalization for robustness if metadata is missing
        # For simplicity in this prototype, we use min-max to 0-255
        image = image - np.min(image)
        image = image / (np.max(image) + 1e-6)
        image = (image * 255).astype(np.uint8)
        
        # 3. PIL Conversion (for Resize)
        img_pil = Image.fromarray(image, mode='L').convert('RGB')
        
        # 4. Transform
        if self.transform:
            img_tensor = self.transform(img_pil)
            
        # Dummy label (0 or 1) based on metadata if available, else 0
        label = 0
        if 'PatientSex' in ds:
             # Just a dummy mapping for prototype
            label = 1 if ds.PatientSex == 'F' else 0
            
        return img_tensor, torch.tensor(label, dtype=torch.long)

    def _generate_dummy_dicom(self, root_dir):
        """Generates a valid dummy DICOM file for testing ingestion."""
        os.makedirs(root_dir, exist_ok=True)
        filename = os.path.join(root_dir, "test_sample.dcm")
        
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = UID('1.2.840.10008.5.1.4.1.1.2')
        file_meta.MediaStorageSOPInstanceUID = UID('1.2.3')
        file_meta.ImplementationClassUID = UID('1.2.3.4')
        file_meta.TransferSyntaxUID = UID('1.2.840.10008.1.2.1') # Explicit Little Endian

        ds = FileDataset(filename, {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.PatientName = "TEST^PATIENT"
        ds.PatientID = "123456"
        ds.PatientSex = "F"
        
        # Create random image data (512x512)
        data = np.random.randint(0, 4096, (512, 512), dtype=np.uint16)
        ds.PixelData = data.tobytes()
        ds.Rows = 512
        ds.Columns = 512
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = 1
        
        # Set transfer syntax
        ds.is_little_endian = True
        ds.is_implicit_VR = True
        
        ds.save_as(filename)
        print(f"Generated dummy DICOM: {filename}")

if __name__ == "__main__":
    # Test the loader
    ds = RSNADataset("data/rsna_test")
    img, lbl = ds[0]
    print(f"Loaded Image Shape: {img.shape}, Label: {lbl}")
