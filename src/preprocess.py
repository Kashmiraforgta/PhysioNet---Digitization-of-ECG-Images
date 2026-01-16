import cv2
import numpy as np
from src.config import cfg

def load_image(path, grayscale=True):
    """Loads an image from path."""
    flags = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"Image not found at {path}")
    return img

def resize_pad(img, target_size, pad_value=255):
    """
    Resizes image to target_size while maintaining aspect ratio, padding with pad_value.
    target_size: (H, W)
    """
    h, w = img.shape[:2]
    target_h, target_w = target_size
    
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create canvas
    if len(img.shape) == 3:
        canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    else:
        canvas = np.full((target_h, target_w), pad_value, dtype=np.uint8)
        
    # Center the image
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    
    return canvas, (scale, y_off, x_off)

def normalize_image(img):
    """Normalizes image to [0, 1]."""
    return img.astype(np.float32) / 255.0

def preprocess_pipeline(path):
    """Full preprocessing pipeline: Load -> Resize/Pad -> Normalize"""
    img = load_image(path, grayscale=cfg.GRAYSCALE)
    img_resized, _ = resize_pad(img, cfg.IMAGE_SIZE)
    img_norm = normalize_image(img_resized)
    return img_norm
