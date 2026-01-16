import torch
from src.models.unet import UNet
from src.config import cfg
from src.utils import get_device

class GridRemover:
    def __init__(self, checkpoint_path=None):
        self.device = get_device()
        # Input: 1 channel (grayscale), Output: 1 channel (clean image)
        self.model = UNet(n_channels=1, n_classes=1).to(self.device)
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        self.model.eval()

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

    def remove_grid(self, img_tensor):
        """
        img_tensor: (B, 1, H, W) normalized
        Returns: (B, 1, H, W) clean image
        """
        with torch.no_grad():
            output = self.model(img_tensor.to(self.device))
            return torch.sigmoid(output) # Assuming target is binary mask or normalized image
