import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from prepare import make_dataloader, evaluate
from final_model import VerticalMongolianOCR

# ================= 损失函数 =================

def dice_loss_with_logits(logits, targets):
    p = torch.sigmoid(logits)
    num = 2.0 * (p * targets).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
    return 1.0 - (num / den).mean()

def focal_bce_with_logits(logits, targets, alpha=0.75, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    at = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (at * ((1.0 - pt) ** gamma) * bce).mean()

def detection_loss(logits, targets):
    return 0.6 * focal_bce_with_logits(logits, targets) + 0.4 * dice_loss_with_logits(logits, targets)

def sequence_loss(logits, targets, target_lengths):
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()
    input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=logits.device)
    packed = [t[: int(l)] for t, l in zip(targets, target_lengths.tolist()) if int(l) > 0]
    if len(packed) == 0:
        return logits.sum() * 0.0
    flat_targets = torch.cat(packed, dim=0).to(logits.device, dtype=torch.long)
    return F.ctc_loss(log_probs, flat_targets, input_lengths, target_lengths.to(dtype=torch.long), blank=0, zero_infinity=True)

# ================= 数据解析 =================

def move_targets_list(labels, device):
    seq = []
    for t in labels:
        if isinstance(t, list) and len(t) > 0 and isinstance(t[0], list):
            flat_t = [item for sublist in t for item in sublist]
            tt = torch.tensor(flat_t)
        else:
            tt = t if isinstance(t, torch.Tensor) else torch.tensor(t)
        seq.append(tt.to(device=device, dtype=torch.long).view(-1))
    lens = torch.tensor([len(t) for t in seq], device=device, dtype=torch.long)
    return seq, lens

def parse_batch(batch, device):
    if hasattr(batch, "__getitem__") and len(batch) >= 4:
        # batch[0]: images, batch[1]: masks, batch[2]: boxes, batch[3]: texts
        return batch[0].to(device), batch[1].to(device), *move_targets_list(batch[3], device)
    raise TypeError("Unsupported batch format")

# ================= 验证 =================

@torch.no_grad()
def quick_val(model, val_loader, device, max_batches=20):
    model.eval()
    total = 0.0
    n = 0
    for batch in val_loader:
        if n >= max_batches:
            break
        images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            det_logits, rec_logits = model(images)
            det_targets = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
            loss = detection_loss(det_logits, det_targets) + 1.1 * sequence_loss(rec_logits, seq_targets, seq_lengths)
        total += float(loss)
        n += 1
    return total / max(n, 1)

# ================= 训练循环 =================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    
    # 你可以修改这里的 batch_size 以及 worker 数量以适配 GPU
    train_loader = make_dataloader(split="train")
    val_loader = make_dataloader(split="val")

    print(f"初始化 VerticalMongolianOCR 模型 (运行在 {device} 上)...")
    model = VerticalMongolianOCR(base=40).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # 设置收敛训练的总 Epoch
    epochs = 100
    best_val_bpb = float('inf')
    os.makedirs("checkpoints", exist_ok=True)
    
    print(f"开始 {epochs} 个 Epoch 的主工程长时间训练...")
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        start_time = time.time()
        
        for step, batch in enumerate(train_loader):
            images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                det_logits, rec_logits = model(images)
                det_targets = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
                loss = detection_loss(det_logits, det_targets) + 1.1 * sequence_loss(rec_logits, seq_targets, seq_lengths)
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            if (step + 1) % 20 == 0:
                print(f"[Epoch {epoch}/{epochs}] [Step {step+1}/{len(train_loader)}] Loss: {loss.item():.4f}", flush=True)
                
        epoch_time = time.time() - start_time
        print(f"\n--- Epoch {epoch} 训练完成，耗时 {epoch_time:.1f} 秒 ---", flush=True)
        
        # 每轮 Epoch 结束后进行验证
        model.eval()
        print("开始验证...", flush=True)
        val_bpb = quick_val(model, val_loader, device, max_batches=100)
        
        print(f"> Validation BPB: {val_bpb:.6f}", flush=True)
        
        # 保存最佳模型
        if val_bpb < best_val_bpb:
            best_val_bpb = val_bpb
            save_path = os.path.join("checkpoints", "best_vertical_mongolian_ocr.pth")
            torch.save(model.state_dict(), save_path)
            print(f">>> [突破] 新的最佳模型已保存到 {save_path}！(BPB: {best_val_bpb:.6f}) <<<", flush=True)
        print("=" * 60 + "\n", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Exception: {e}", flush=True)
