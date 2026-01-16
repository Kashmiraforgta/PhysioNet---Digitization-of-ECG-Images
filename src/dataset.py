import os
import torch
from torch.utils.data import Dataset
import numpy as np
from src.preprocess import preprocess_pipeline
from src.config import cfg

class ECGDataset(Dataset):
    def __init__(self, image_paths, label_paths=None, transform=None):
        """
        image_paths: List of paths to images.
        label_paths: List of paths to ground truth signal files (e.g., .npy or .csv).
        """
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load and preprocess image
        # Returns (1, H, W) tensor
        img_numpy = preprocess_pipeline(img_path)
        img_tensor = torch.from_numpy(img_numpy).unsqueeze(0) 
        
        sample = {'image': img_tensor, 'path': img_path}
        
        if self.label_paths:
            label_path = self.label_paths[idx]
            # Placeholder loading - assume .npy for now
            # Signals should be (12, L)
            if os.path.exists(label_path):
                signals = np.load(label_path)
                sample['signal'] = torch.from_numpy(signals).float()
            else:
                # Dummy signal for testing if file missing
                sample['signal'] = torch.zeros((cfg.NUM_LEADS, cfg.SIGNAL_LENGTH))
                
        return sample
