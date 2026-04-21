"""
Baseline Text Detection script taking over the original nanoGPT logic.
Trains a simple CNN/FPN binary segmentation network within the TIME_BUDGET.
Uses BCE (Binary Cross Entropy) to learn text masks and evaluates using F-measure.
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import make_dataloader, evaluate_fmeasure, TIME_BUDGET

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# -----------------------------------------------------------------------------
# Baseline 2D Vision Model For Text Box Detection
# -----------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class SimpleFPNTextDetector(nn.Module):
    """
    A light-weight detection architecture predicting 1-channel segmentation mask
    (probability of text).
    """
    def __init__(self):
        super().__init__()
        # Encoder (Fake ResNet)
        self.enc1 = ConvBlock(3, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)
        
        # Up-sampling layers for Feature Pyramid Network
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.up3 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        
        # Decoder mapping fused features to prediction
        self.dec = ConvBlock(16 + 32 + 64, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)
        
    def forward(self, x):
        # Forward pass
        e1 = self.enc1(x)                                    # e.g., 256x256
        e2 = self.enc2(F.max_pool2d(e1, kernel_size=2))      # e.g., 128x128
        e3 = self.enc3(F.max_pool2d(e2, kernel_size=2))      # e.g., 64x64
        
        # Feature Pyramid Fusion
        u3 = self.up3(e3)
        u2 = self.up2(e2)
        
        c = torch.cat([e1, u2, u3], dim=1)                   # Concatenate multi-scale
        
        out = self.dec(c)
        return self.head(out)

# -----------------------------------------------------------------------------
# Training Loop
# -----------------------------------------------------------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed(1337)
        # Enable tf32 for fast matmuls on Ampere+
        torch.set_float32_matmul_precision('high')
        
    print(f"Using device: {device}")
    
    # 1. Init Data
    train_loader = make_dataloader(BATCH_SIZE, "train")
    
    # 2. Init Model
    model = SimpleFPNTextDetector().to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    num_params_M = num_params / 1e6
    print(f"Model instantiated with {num_params_M:.3f}M parameters")
    
    # 3. Optimizers
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # We use BCEWithLogitsLoss because head outputs unnormalized logits
    loss_fn = nn.BCEWithLogitsLoss()
    
    # 4. Optional Initial Eval
    print("Running initial evaluation to establish baseline...")
    initial_score = evaluate_fmeasure(model, BATCH_SIZE)
    print(f"Initial Score (1 - F-measure): {initial_score:.6f}")
    
    # 5. Timer and Metrics
    t0 = time.time()
    steps = 0
    total_samples = 0
    
    model.train()
    
    print(f"============================================================")
    print(f"Starting Training! Fixed budget: {TIME_BUDGET} seconds")
    print(f"============================================================")
    
    # We loop epochs continuously, and break purely based on time
    timeout = False
    epoch = 0
    
    # Using torch AMP (Automatic Mixed Precision) for fast training
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))
    
    while not timeout:
        epoch += 1
        for x, y in train_loader:
            if time.time() - t0 > TIME_BUDGET:
                timeout = True
                break
                
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(x)
                loss = loss_fn(logits, y)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            steps += 1
            total_samples += BATCH_SIZE
            
            # Very lightweight logging
            if steps % 10 == 0:
                print(f"Epoch {epoch} | Step {steps} | Loss: {loss.item():.4f}")
                
    # 6. Final Evaluation logging
    total_time = time.time() - t0
    final_score = evaluate_fmeasure(model, BATCH_SIZE)
    
    if device == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_vram_mb = 0.0

    print("---")
    # THE AGENT grep "^val_bpb:" run.log EXPECTS THIS exact format line:
    print(f"val_bpb:          {final_score:.6f}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"total_seconds:    {total_time:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"total_tokens_M:   {total_samples / 1e6:.2f}")
    print(f"num_steps:        {steps}")
    print(f"num_params_M:     {num_params_M:.3f}")
    print(f"depth:            3")

if __name__ == "__main__":
    main()
