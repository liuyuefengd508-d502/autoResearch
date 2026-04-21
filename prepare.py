"""
One-time data preparation for autoresearch experiments (CV Text Detection Adaptation).
Synthesizes a toy dataset simulating MSRA-TD500 multi-directional text on noisy backgrounds
to guarantee a reliable, instant setup for the autonomous loop.

Usage:
    python prepare.py
"""

import os
import time
import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
EVAL_SAMPLES = 200       # number of samples for val eval

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
DATA_DIR = os.path.join(CACHE_DIR, "data_cv")
IMG_SIZE = 256
NUM_TRAIN = 1000
NUM_VAL = EVAL_SAMPLES

# ---------------------------------------------------------------------------
# Data Generation (Synthetic MSRA-TD500-like)
# ---------------------------------------------------------------------------

def generate_synthetic_data(num_samples, split):
    """Generates images with noisy backgrounds and slanted 'text' lines (rectangles),
    and binary masks for supervised learning."""
    img_dir = os.path.join(DATA_DIR, split, "images")
    mask_dir = os.path.join(DATA_DIR, split, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    np.random.seed(42 if split == "val" else int(time.time() * 1000) % 1000000)
    
    print(f"Generating {num_samples} synthetic {split} samples...")
    for i in range(num_samples):
        # Noisy background
        bg_color = np.random.randint(150, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        noise = np.random.normal(0, 15, (IMG_SIZE, IMG_SIZE, 3)).astype(np.uint8)
        img = cv2.add(bg_color, noise)
        
        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        
        # Draw 3-10 random text lines (rectangles with rotation)
        num_texts = np.random.randint(3, 10)
        for _ in range(num_texts):
            cx = np.random.randint(0, IMG_SIZE)
            cy = np.random.randint(0, IMG_SIZE)
            # Simulate long thin vertical/horizontal texts (Mongolian/Chinese)
            w = np.random.randint(10, 30)
            h = np.random.randint(50, 150)
            angle = np.random.uniform(-45, 45) # Random rotation
            
            rect = ((cx, cy), (w, h), angle)
            box = cv2.boxPoints(rect).astype(np.int32)
            
            # Draw text placeholder (darker color) on image
            text_color = np.random.randint(0, 100, (3,)).tolist()
            cv2.fillPoly(img, [box], text_color)
            # Draw mask
            cv2.fillPoly(mask, [box], 255)
            
        cv2.imwrite(os.path.join(img_dir, f"{i:05d}.png"), img)
        cv2.imwrite(os.path.join(mask_dir, f"{i:05d}.png"), mask)

# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------

class TextDetectionDataset(Dataset):
    def __init__(self, split):
        self.img_dir = os.path.join(DATA_DIR, split, "images")
        self.mask_dir = os.path.join(DATA_DIR, split, "masks")
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Run prepare.py first! Did not find {self.img_dir}")
        self.files = sorted(os.listdir(self.img_dir))
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        # Load and normalize
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Transpose to CHW
        img = img.transpose(2, 0, 1)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        mask = np.expand_dims(mask, axis=0) # 1HW
        
        return torch.tensor(img), torch.tensor(mask)

def make_dataloader(batch_size, split):
    """Returns a PyTorch dataloader for the generated dataset."""
    dataset = TextDetectionDataset(split)
    # Using small workers for windows compatibility and speed
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split=="train"), 
                      num_workers=0, pin_memory=True, drop_last=True)

# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_fmeasure(model, batch_size, threshold=0.5):
    """
    Computes average Precision, Recall and F-measure over the validation set.
    For the agent's metric tracking, we return (1.0 - F_measure) so the framework
    can keep minimizing it. (0.0 is perfect, 1.0 is worst).
    """
    val_loader = make_dataloader(batch_size, "val")
    model.eval()
    
    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0
    
    device = next(model.parameters()).device
    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        
        # Forward
        preds = model(x)
        preds = torch.sigmoid(preds)
        
        pred_mask = (preds > threshold).float()
        tp = (pred_mask * y).sum()
        fp = (pred_mask * (1 - y)).sum()
        fn = ((1 - pred_mask) * y).sum()
        
        total_tp += tp.item()
        total_fp += fp.item()
        total_fn += fn.item()
        
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f_measure = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    model.train()
    # Return 1 - f_measure so the framework naturally MINIMIZES this metric
    return 1.0 - f_measure

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Cache directory: {CACHE_DIR}")
    print()
    generate_synthetic_data(NUM_TRAIN, "train")
    generate_synthetic_data(NUM_VAL, "val")
    print()
    print("Done! Ready to train visual text detection.")
