import os
import cv2
import numpy as np
import torch
import sys

# Add src to path
sys.path.append(os.getcwd())

from src.infer import run_inference
from src.config import cfg

def create_dummy_image(path):
    # Create a 1000x1000 grayscale image with some lines
    img = np.full((1000, 1000), 255, dtype=np.uint8)
    # Draw some random lines to simulate ECG
    for i in range(12):
        y_offset = 50 + i * 80
        pts = np.array([[x, int(y_offset + 20 * np.sin(x/10))] for x in range(0, 1000, 5)], np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(img, [pts], False, 0, 2)
    
    cv2.imwrite(path, img)
    print(f"Created dummy image at {path}")

def verify():
    # Setup
    test_dir = 'data/test_images'
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
        
    dummy_img_path = os.path.join(test_dir, 'dummy_ecg.png')
    create_dummy_image(dummy_img_path)
    
    output_file = 'submission_test.npy'
    
    # Run Inference with random weights (None checkpoints)
    checkpoints = {
        'grid_removal': None,
        'segmentation': None,
        'refinement': None
    }
    
    print("Running inference dry-run...")
    try:
        run_inference(test_dir, output_file, checkpoints)
        print("Inference completed successfully.")
        
        # Check output
        if os.path.exists(output_file):
            results = np.load(output_file, allow_pickle=True)
            print(f"Output loaded. Number of records: {len(results)}")
            print(f"Signal shape: {results[0]['signal'].shape}")
            
            if results[0]['signal'].shape == (12, cfg.SIGNAL_LENGTH):
                print("VERIFICATION PASSED: Output shape is correct.")
            else:
                print(f"VERIFICATION FAILED: Unexpected shape {results[0]['signal'].shape}")
        else:
            print("VERIFICATION FAILED: Output file not found.")
            
    except Exception as e:
        print(f"VERIFICATION FAILED: Exception occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify()
