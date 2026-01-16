import torch
import torch.nn as nn

class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class RefinementModel(nn.Module):
    """
    Takes a rough 1D signal (and optionally other features) and refines it.
    Input: (B, 1, L) -> Output: (B, 1, L)
    """
    def __init__(self, input_channels=1, hidden_channels=64, output_channels=1):
        super().__init__()
        self.enc1 = ConvBlock1D(input_channels, hidden_channels)
        self.enc2 = ConvBlock1D(hidden_channels, hidden_channels * 2)
        self.enc3 = ConvBlock1D(hidden_channels * 2, hidden_channels * 4)
        
        self.dec1 = ConvBlock1D(hidden_channels * 4, hidden_channels * 2)
        self.dec2 = ConvBlock1D(hidden_channels * 2, hidden_channels)
        self.final = nn.Conv1d(hidden_channels, output_channels, kernel_size=1)
        
    def forward(self, x):
        # Simple U-Net like structure for 1D
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        
        x_up = self.dec1(x3)
        x_up = x_up + x2 # Skip connection
        
        x_up = self.dec2(x_up)
        x_up = x_up + x1 # Skip connection
        
        out = self.final(x_up)
        return out
