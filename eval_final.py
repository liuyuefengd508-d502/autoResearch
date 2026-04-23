import torch
import torch.nn.functional as F
from prepare import make_dataloader
from final_model import VerticalMongolianOCR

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
        return batch[0].to(device), batch[1].to(device), *move_targets_list(batch[3], device)
    raise TypeError("Unsupported batch format")

def detection_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt = torch.exp(-bce)
    focal_loss = 0.25 * (1 - pt)**2 * bce
    
    pred = torch.sigmoid(logits)
    intersection = (pred * targets).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1 - (2 * intersection + 1e-6) / (union + 1e-6)
    
    return focal_loss.mean() + dice_loss.mean()

def sequence_loss(logits, targets, target_lengths):
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
    input_lengths = torch.full((log_probs.size(1),), log_probs.size(0), dtype=torch.long, device=logits.device)
    packed = [t[: int(l)] for t, l in zip(targets, target_lengths.tolist()) if int(l) > 0]
    if len(packed) == 0:
        return torch.tensor(0.0, device=logits.device)
    flat_targets = torch.cat(packed, dim=0).to(logits.device, dtype=torch.long)
    return F.ctc_loss(log_probs, flat_targets, input_lengths, target_lengths.to(dtype=torch.long), blank=0, zero_infinity=True)

@torch.no_grad()
def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}...")
    
    val_loader = make_dataloader(split="val")
    model = VerticalMongolianOCR(base=40).to(device)
    
    try:
        model.load_state_dict(torch.load("checkpoints/best_vertical_mongolian_ocr.pth", map_location=device))
        print("Loaded best_vertical_mongolian_ocr.pth successfully.")
    except Exception as e:
        print(f"Could not load checkpoint: {e}")
        return
        
    model.eval()
    total_loss = 0.0
    n = 0
    max_batches = 100
    
    for batch in val_loader:
        if n >= max_batches:
            break
        images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            det_logits, rec_logits = model(images)
            det_targets = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
            loss = detection_loss(det_logits, det_targets) + 1.1 * sequence_loss(rec_logits, seq_targets, seq_lengths)
        total_loss += float(loss)
        n += 1
        
    val_bpb = total_loss / max(n, 1)
    print(f"Final Validation BPB: {val_bpb:.6f}")

if __name__ == "__main__":
    evaluate_model()
