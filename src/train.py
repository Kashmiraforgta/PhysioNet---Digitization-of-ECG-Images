import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.config import cfg
from src.dataset import ECGDataset
from src.models.unet import UNet
from src.models.refinement import RefinementModel
from src.utils import get_device, ensure_dir
import os

def train_model(model_type, data_dir, epochs=10, batch_size=16):
    device = get_device()
    print(f"Training {model_type} on {device}")
    
    # Placeholder for data paths - user needs to populate 'data' folder
    # In a real scenario, we'd glob the files
    train_images = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.png')]
    # Assuming labels have same name but different extension or dir
    train_labels = [f.replace('.png', '.npy') for f in train_images] 
    
    dataset = ECGDataset(train_images, train_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    if model_type == 'grid_removal':
        model = UNet(n_channels=1, n_classes=1).to(device)
        criterion = nn.MSELoss() # Or L1, or Perceptual
    elif model_type == 'segmentation':
        model = UNet(n_channels=1, n_classes=cfg.NUM_LEADS + 1).to(device) # +1 for background
        criterion = nn.CrossEntropyLoss()
    elif model_type == 'refinement':
        model = RefinementModel().to(device)
        criterion = nn.MSELoss()
    else:
        raise ValueError("Unknown model type")
        
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch in dataloader:
            images = batch['image'].to(device)
            
            # Dummy targets logic for the skeleton
            if model_type == 'grid_removal':
                # Target would be clean image
                targets = images # Placeholder: Autoencoder style if no clean data
            elif model_type == 'segmentation':
                # Target would be masks
                targets = torch.zeros(images.size(0), images.size(2), images.size(3)).long().to(device)
            elif model_type == 'refinement':
                # Target would be clean signal
                targets = batch['signal'].to(device)
                
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataloader):.4f}")
        
        # Save checkpoint
        ensure_dir(cfg.OUTPUT_DIR)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_loss,
        }, os.path.join(cfg.OUTPUT_DIR, f"{model_type}_checkpoint.pth"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=['grid_removal', 'segmentation', 'refinement'])
    parser.add_argument('--data_dir', type=str, default='data/train_images')
    args = parser.parse_args()
    
    train_model(args.model, args.data_dir)
