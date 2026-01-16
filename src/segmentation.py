import torch
from src.models.unet import UNet
from src.config import cfg
from src.utils import get_device

class LeadSegmenter:
    def __init__(self, checkpoint_path=None):
        self.device = get_device()
        # Input: 1 channel (clean image), Output: 13 channels (12 leads + background)
        self.model = UNet(n_channels=1, n_classes=cfg.NUM_LEADS + 1).to(self.device)
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        self.model.eval()

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

    def segment(self, img_tensor):
        """
        img_tensor: (B, 1, H, W)
        Returns: (B, 13, H, W) logits or probabilities
        """
        with torch.no_grad():
            output = self.model(img_tensor.to(self.device))
            return torch.softmax(output, dim=1)
