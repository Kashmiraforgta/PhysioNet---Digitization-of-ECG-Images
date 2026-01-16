import numpy as np
import cv2
from src.config import cfg

def extract_signal_from_mask(mask):
    """
    Extracts 1D signal from a binary mask (H, W) where 1 is signal and 0 is background.
    Returns: 1D array of length W.
    """
    h, w = mask.shape
    signal = np.zeros(w)
    
    # Iterate over columns
    for col in range(w):
        rows = np.where(mask[:, col] > 0.5)[0]
        if len(rows) > 0:
            # Center of mass
            signal[col] = np.mean(rows)
        else:
            # Handle missing data (interpolate or hold previous)
            signal[col] = signal[col-1] if col > 0 else h // 2
            
    # Invert Y axis (image coordinates vs plot coordinates)
    signal = h - signal
    return signal

def pixels_to_physical(signal_pixels, img_height, gain=10.0, speed=25.0, dpi=None):
    """
    Converts pixel signal to physical units (mV).
    This is a simplified conversion. In reality, we need to detect the grid size.
    For now, we assume the image height corresponds to a fixed mV range or learn it.
    
    If we assume the full height is, say, 40mm (standard ECG paper height often varies),
    and 10mm = 1mV.
    """
    # Placeholder conversion: Center the signal and scale
    # Assuming signal is centered around h/2
    centered = signal_pixels - (img_height / 2)
    
    # Heuristic scaling - this needs to be calibrated with grid detection
    # For now, just return centered pixels as "raw" units
    return centered

def digitize_lead(segmentation_mask, lead_idx):
    """
    segmentation_mask: (H, W) probability map for a specific lead.
    """
    # Threshold
    binary_mask = (segmentation_mask > 0.5).astype(np.float32)
    
    # Extract
    raw_signal = extract_signal_from_mask(binary_mask)
    
    # Convert
    physical_signal = pixels_to_physical(raw_signal, segmentation_mask.shape[0])
    
    return physical_signal
