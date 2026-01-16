import os
import random
import numpy as np
import torch
from src.config import cfg

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
