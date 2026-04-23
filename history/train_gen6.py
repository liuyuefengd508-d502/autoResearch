import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from prepare import make_dataloader, NUM_CLASSES, evaluate


class AsymConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, (7, 1), stride=stride, padding=(3, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, (1, 3), padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)
        self.skip = nn.Identity() if (in_c == out_c and stride == 1) else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.skip(x))


class VerticalTPSLite(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.loc = nn.Sequential(
            nn.Conv2d(c, h, 3, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.ReLU(inplace=True),
            nn.Conv2d(h, h, (5, 1), padding=(2, 0), groups=h, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(h, 1, 1),
        )

    def forward(self, x):
        b, _, h, w = x.shape
        off = self.loc(x).mean(dim=3).tanh() * 0.2
        yy = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, h, 1, 1).expand(b, h, w, 1)
        xx = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, w, 1).expand(b, h, w, 1)
        offx = off.permute(0, 2, 1).unsqueeze(2).expand(b, h, w, 1)
        grid = torch.cat([xx + offx, yy], dim=3)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return x + warped


class VerticalBiTrackAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.h_path = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 7, padding=3, groups=h, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, c, 1), nn.Sigmoid(),
        )
        self.w_path = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 7, padding=3, groups=h, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, c, 1), nn.Sigmoid(),
        )
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h_ctx = self.h_path(x.mean(dim=3)).unsqueeze(-1)
        w_ctx = self.w_path(x.mean(dim=2)).unsqueeze(-2)
        out = x * (1.0 + 0.5 * h_ctx + 0.5 * w_ctx)
        return self.act(self.proj(out) + x)


class VerticalGlyphMixer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.stroke = nn.Sequential(
            nn.Conv2d(c, c, (9, 1), padding=(4, 0), groups=c, bias=False),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv1d(c, c, 11, padding=5, groups=c, bias=False),
            nn.Conv1d(c, c, 1, bias=False),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        s = self.stroke(x)
        g = self.gate(x.mean(dim=3)).unsqueeze(-1)
        m = x * (1.0 + g)
        return self.fuse(torch.cat([s, m], dim=1)) + x


class VerticalColumnCrossGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.col_embed = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 9, padding=4, groups=h, bias=False),
            nn.ReLU(inplace=True),
        )
        self.to_h = nn.Conv1d(h, c, 1, bias=False)
        self.to_spatial = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        col = self.col_embed(x.mean(dim=2))
        col_gate = torch.sigmoid(self.to_h(col)).unsqueeze(2)
        row_hint = torch.sigmoid(col.mean(dim=1, keepdim=True)).unsqueeze(2)
        y = x * (1.0 + col_gate)
        y = y * (1.0 + row_hint)
        return F.relu(self.bn(self.to_spatial(y)) + x, inplace=True)


class VerticalLineMemory(nn.Module):
    """Elegant mutation: directional residual memory along height to stabilize connected vertical glyph chains."""
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.pre = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.mix = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 15, padding=7, groups=h, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, c * 2, 1, bias=False),
        )
        self.out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        y = self.pre(x)
        seq = y.mean(dim=3)
        mem_f = torch.cumsum(seq, dim=2)
        mem_b = torch.cumsum(seq.flip(2), dim=2).flip(2)
        mem = (mem_f + mem_b) / max(seq.size(2), 1)
        gate, bias = self.mix(mem).chunk(2, dim=1)
        z = x * (1.0 + torch.sigmoid(gate).unsqueeze(-1)) + bias.unsqueeze(-1)
        return F.relu(self.out(z) + x, inplace=True)


class StripPooling(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(c // 2, 16)
        self.attn = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, 1, 1))

    def forward(self, x):
        a = torch.softmax(self.attn(x), dim=3)
        avg = (x * a).sum(dim=3)
        mx = x.amax(dim=3)
        return (0.5 * (avg + mx)).permute(0, 2, 1)


class CRNNRecognizer(nn.Module):
    def __init__(self, c, hidden=160):
        super().__init__()
        self.rnn = nn.LSTM(c, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        y, _ = self.rnn(x)
        return self.fc(y)


class SimpleFPNTextDetector(nn.Module):
    def __init__(self, base=40):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            AsymConvBlock(base, base),
        )
        self.stage2 = nn.Sequential(AsymConvBlock(base, base * 2, stride=2), AsymConvBlock(base * 2, base * 2))
        self.stage3 = nn.Sequential(AsymConvBlock(base * 2, base * 4, stride=2), AsymConvBlock(base * 4, base * 4))
        self.stage4 = nn.Sequential(AsymConvBlock(base * 4, base * 6, stride=2), AsymConvBlock(base * 6, base * 6))
        c = base * 2
        self.lat2 = nn.Conv2d(base * 2, c, 1)
        self.lat3 = nn.Conv2d(base * 4, c, 1)
        self.lat4 = nn.Conv2d(base * 6, c, 1)
        self.out2 = AsymConvBlock(c, c)
        self.out3 = AsymConvBlock(c, c)
        self.out4 = AsymConvBlock(c, c)
        self.fuse = AsymConvBlock(c, c)
        self.det_head = nn.Sequential(AsymConvBlock(c, c), nn.Conv2d(c, 1, 1))
        self.rec_proj = nn.Sequential(AsymConvBlock(c, c), nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.vstn = VerticalTPSLite(c)
        self.bi_attn = VerticalBiTrackAttention(c)
        self.glyph = VerticalGlyphMixer(c)
        self.col_gate = VerticalColumnCrossGate(c)
        self.line_mem = VerticalLineMemory(c)
        self.pool = StripPooling(c)
        self.recognizer = CRNNRecognizer(c)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        p4 = self.out4(self.lat4(c4))
        p3 = self.out3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
        p2 = self.out2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest"))
        fused = self.fuse(p2 + F.interpolate(p3, size=p2.shape[-2:], mode="nearest") + F.interpolate(p4, size=p2.shape[-2:], mode="nearest"))
        det_logits = self.det_head(fused)
        rec_feat = self.line_mem(self.col_gate(self.glyph(self.bi_attn(self.vstn(self.rec_proj(fused))))))
        rec_logits = self.recognizer(self.pool(rec_feat))
        return det_logits, rec_logits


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
    packed = [t[:int(l)] for t, l in zip(targets, target_lengths.tolist()) if int(l) > 0]
    if not packed:
        return logits.sum() * 0.0
    flat_targets = torch.cat(packed, dim=0).to(logits.device, dtype=torch.long)
    return F.ctc_loss(log_probs, flat_targets, input_lengths, target_lengths.to(dtype=torch.long), blank=0, zero_infinity=True)


def move_targets_list(labels, device):
    seq = []
    for t in labels:
        tt = t if isinstance(t, torch.Tensor) else torch.tensor(t)
        seq.append(tt.to(device=device, dtype=torch.long).view(-1))
    lens = torch.tensor([len(t) for t in seq], device=device, dtype=torch.long)
    return seq, lens


def parse_batch(batch, device):
    if isinstance(batch, dict):
        return batch["image"].to(device), batch["heatmap"].to(device), *move_targets_list(batch["labels"], device)
    if isinstance(batch, (list, tuple)) and len(batch) > 0 and isinstance(batch[0], dict):
        imgs = torch.stack([x["image"] for x in batch]).to(device)
        heat = torch.stack([x["heatmap"] for x in batch]).to(device)
        return imgs, heat, *move_targets_list([x["labels"] for x in batch], device)
    if isinstance(batch, (list, tuple)) and len(batch) >= 3:
        return batch[0].to(device), batch[1].to(device), *move_targets_list(batch[2], device)
    raise TypeError("Unsupported batch format")


@torch.no_grad()
def quick_val(model, val_loader, device, max_batches=6):
    model.eval()
    total, n = 0.0, 0
    for batch in val_loader:
        if n >= max_batches:
            break
        images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
        det_logits, rec_logits = model(images)
        det_targets = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
        total += float(detection_loss(det_logits, det_targets) + sequence_loss(rec_logits, seq_targets, seq_lengths))
        n += 1
    return total / max(n, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    train_loader = make_dataloader(split="train")
    val_loader = make_dataloader(split="val")
    model = SimpleFPNTextDetector(base=40).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    deadline, step = time.time() + 300.0, 0
    while time.time() < deadline - 20:
        model.train()
        for batch in train_loader:
            if time.time() >= deadline - 20:
                break
            images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                det_logits, rec_logits = model(images)
                det_targets = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
                loss = detection_loss(det_logits, det_targets) + 1.15 * sequence_loss(rec_logits, seq_targets, seq_lengths)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step % 80 == 0:
                _ = quick_val(model, val_loader, device)
    model.eval()
    metrics = evaluate(model, val_loader, device=device)
    if isinstance(metrics, dict):
        val_bpb = float(metrics["val_bpb"]) if "val_bpb" in metrics else (1.0 - float(metrics.get("f_measure", metrics.get("F_Measure", 0.0)))) + (1.0 - float(metrics.get("word_accuracy", metrics.get("Word_Accuracy", 0.0))))
    else:
        val_bpb = float(metrics)
    peak_vram_mb = 0.0 if device.type != "cuda" else torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    print(f"val_bpb: {val_bpb:.6f}")
    print(f"peak_vram_mb: {peak_vram_mb:.1f}")


if __name__ == "__main__":
    main()