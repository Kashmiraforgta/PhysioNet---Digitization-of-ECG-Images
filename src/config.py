import os

class Config:
    # Data Paths
    DATA_ROOT = "data"
    TRAIN_IMAGES_DIR = os.path.join(DATA_ROOT, "train_images")
    TEST_IMAGES_DIR = os.path.join(DATA_ROOT, "test_images")
    OUTPUT_DIR = "output"
    
    # Image Parameters
    IMAGE_SIZE = (512, 512)  # Target size for resizing (H, W)
    GRAYSCALE = True
    
    # Signal Parameters
    SAMPLING_RATE = 500  # Hz
    NUM_LEADS = 12
    LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    SIGNAL_LENGTH = 5000 # 10 seconds at 500Hz
    
    # Training Parameters
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 20
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    # Random Seed
    SEED = 42

cfg = Config()
