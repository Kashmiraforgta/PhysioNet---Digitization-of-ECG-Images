# Kaggle ECG Digitization

## Overview
This project aims to digitize ECG images into 12-lead time-series signals for the "PhysioNet – Digitization of ECG Images" Kaggle competition. The pipeline includes image preprocessing, grid removal, lead segmentation, signal extraction, and refinement.

## Project Structure
```
.
├── src/                # Source code
│   ├── models/         # PyTorch model definitions
│   ├── config.py       # Configuration settings
│   ├── preprocess.py   # Image processing utilities
│   ├── dataset.py      # Data loading and augmentation
│   ├── digitize.py     # Signal extraction logic
│   ├── metric.py       # Evaluation metrics
│   └── ...
├── notebooks/          # Jupyter notebooks for experiments and inference
├── data/               # Local data storage (ignored in git)
└── README.md
```

## Setup
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Configure paths in `src/config.py`.

## Usage
- **Training**: Run `python src/train.py` (to be implemented).
- **Inference**: Use `notebooks/inference_submission.ipynb` to generate `submission.csv`.

## Models
- **Grid Removal**: U-Net based image restoration.
- **Segmentation**: U-Net/MaskRCNN for lead detection.
- **Refinement**: 1D CNN for signal correction.
