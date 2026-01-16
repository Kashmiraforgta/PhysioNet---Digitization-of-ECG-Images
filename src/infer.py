import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.config import cfg
from src.preprocess import preprocess_pipeline
from src.grid_removal import GridRemover
from src.segmentation import LeadSegmenter
from src.digitize import digitize_lead
from src.models.refinement import RefinementModel
from src.utils import get_device

def run_inference(image_dir, output_file, checkpoints):
    device = get_device()
    
    # Load Models
    print("Loading models...")
    grid_remover = GridRemover(checkpoints.get('grid_removal'))
    segmenter = LeadSegmenter(checkpoints.get('segmentation'))
    
    refiner = RefinementModel().to(device)
    if checkpoints.get('refinement'):
        refiner.load_state_dict(torch.load(checkpoints['refinement'], map_location=device)['model_state_dict'])
    refiner.eval()
    
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    results = []
    
    print(f"Processing {len(image_files)} images...")
    for img_file in tqdm(image_files):
        img_path = os.path.join(image_dir, img_file)
        
        # 1. Preprocess
        img_numpy = preprocess_pipeline(img_path) # (1, H, W)
        img_tensor = torch.from_numpy(img_numpy).unsqueeze(0).to(device) # (1, 1, H, W)
        
        # 2. Grid Removal
        clean_img = grid_remover.remove_grid(img_tensor)
        
        # 3. Segmentation
        seg_logits = segmenter.segment(clean_img) # (1, 13, H, W)
        seg_probs = seg_logits.cpu().numpy()[0] # (13, H, W)
        
        # 4. Digitize per lead
        record_signals = []
        for i in range(cfg.NUM_LEADS):
            # Lead index i (assuming 0-11 are leads, 12 is background)
            lead_mask = seg_probs[i]
            raw_signal = digitize_lead(lead_mask, i)
            
            # Resample to target length if necessary
            if len(raw_signal) != cfg.SIGNAL_LENGTH:
                raw_signal = np.interp(
                    np.linspace(0, 1, cfg.SIGNAL_LENGTH),
                    np.linspace(0, 1, len(raw_signal)),
                    raw_signal
                )
            record_signals.append(raw_signal)
            
        # Stack: (1, 12, L)
        signals_tensor = torch.tensor(np.array(record_signals)).float().unsqueeze(0).to(device)
        
        # 5. Refinement
        with torch.no_grad():
            # Refinement model expects (B, 12, L) or (B, 1, L) depending on design
            # Here assuming per-channel refinement or modified model
            # For simplicity, let's assume the refiner takes (B, 12, L) -> (B, 12, L)
            # But our definition was (B, 1, L). Let's loop or change model.
            # Let's loop for now.
            refined_signals = []
            for i in range(cfg.NUM_LEADS):
                s = signals_tensor[:, i:i+1, :] # (1, 1, L)
                r = refiner(s)
                refined_signals.append(r.cpu().numpy()[0, 0])
        
        # Flatten for submission or keep structured
        # Kaggle usually wants a specific format. Let's assume one row per record, columns = signal points
        # Or a parquet file with array columns.
        
        # For this skeleton, let's just save the ID and the shape
        results.append({
            'id': os.path.splitext(img_file)[0],
            'signal': np.array(refined_signals) # (12, 5000)
        })
        
    # Save results
    # Placeholder: Saving as simple pickle or similar, user needs to adjust for competition format
    print(f"Saving results to {output_file}...")
    # pd.DataFrame(results).to_csv(output_file, index=False) 
    # Using numpy save for complex array data
    np.save(output_file, results)

if __name__ == "__main__":
    # Example usage
    checkpoints = {
        'grid_removal': None, # 'output/grid_removal_checkpoint.pth',
        'segmentation': None, # 'output/segmentation_checkpoint.pth',
        'refinement': None # 'output/refinement_checkpoint.pth'
    }
    run_inference('data/test_images', 'submission.npy', checkpoints)
