import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from prepare import make_dataloader, NUM_CLASSES, evaluate


class AsymConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.v = nn.Conv2d(in_c, out_c, (7, 1), stride=stride, padding=(3, 0), bias=False)
        self.h = nn.Conv2d(out_c, out_c, (1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Identity() if in_c == out_c and stride == 1 else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x):
        y = F.relu(self.bn1(self.v(x)), inplace=True)
        y = self.bn2(self.h(y))
        return F.relu(y + self.skip(x), inplace=True)


class TripletLiteAttention(nn.Module):
    # Creative mutation: lightweight height/width/channel interaction before FPN heads.
    def __init__(self, c):
        super().__init__()
        mid = max(8, c // 4)
        self.h_gate = nn.Sequential(
            nn.Conv1d(c, mid, 7, padding=3, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, c, 1, bias=False),
            nn.Sigmoid(),
        )
        self.w_gate = nn.Sequential(
            nn.Conv1d(c, mid, 7, padding=3, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, c, 1, bias=False),
            nn.Sigmoid(),
        )
        self.c_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h_ctx = self.h_gate(x.mean(dim=3)).unsqueeze(-1)
        w_ctx = self.w_gate(x.mean(dim=2)).unsqueeze(-2)
        c_ctx = self.c_gate(x)
        return x * (h_ctx + w_ctx + c_ctx) / 3.0


class VerticalSeamAttentionPool(nn.Module):
    def __init__(self, c, out_h=32, out_w=8):
        super().__init__()
        g = max(1, c // 8)
        self.out_h, self.out_w = out_h, out_w
        self.score = nn.Sequential(
            nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=g, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 1, 1),
        )
        self.ctx = nn.Sequential(
            nn.Conv1d(c, c, 9, padding=4, groups=g, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(c, c, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        attn = torch.softmax(self.score(x).flatten(2), dim=-1).view(b, 1, h, w)
        seam = (x * attn).sum(dim=3, keepdim=True)
        gate = self.ctx(seam.squeeze(-1)).unsqueeze(-1)
        fused = x + gate * seam.expand(-1, -1, -1, w)
        return F.adaptive_avg_pool2d(fused, (self.out_h, self.out_w))


class DetectorOCR(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [32, 64, 96, 128]
        self.stem = nn.Sequential(
            nn.Conv2d(3, ch[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(inplace=True),
            AsymConvBlock(ch[0], ch[0]),
        )
        self.s2 = nn.Sequential(AsymConvBlock(ch[0], ch[1], stride=2), AsymConvBlock(ch[1], ch[1]))
        self.s3 = nn.Sequential(AsymConvBlock(ch[1], ch[2], stride=2), AsymConvBlock(ch[2], ch[2]))
        self.s4 = nn.Sequential(AsymConvBlock(ch[2], ch[3], stride=2), AsymConvBlock(ch[3], ch[3]))

        self.lat2 = nn.Conv2d(ch[1], 64, 1)
        self.lat3 = nn.Conv2d(ch[2], 64, 1)
        self.lat4 = nn.Conv2d(ch[3], 64, 1)
        self.fpn2 = AsymConvBlock(64, 64)
        self.fpn3 = AsymConvBlock(64, 64)
        self.fpn4 = AsymConvBlock(64, 64)
        self.triplet = TripletLiteAttention(64)

        self.det_head = nn.Sequential(AsymConvBlock(64, 64), nn.Conv2d(64, 1, 1))

        self.pool = VerticalSeamAttentionPool(64, out_h=32, out_w=8)
        self.rec_pre = nn.Sequential(
            AsymConvBlock(64, 96),
            nn.Conv2d(96, 96, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(96 * 8, 160, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.cls = nn.Linear(320, NUM_CLASSES)

    def forward(self, x):
        x1 = self.stem(x)
        x2 = self.s2(x1)
        x3 = self.s3(x2)
        x4 = self.s4(x3)

        p4 = self.fpn4(self.lat4(x4))
        p3 = self.fpn3(self.lat3(x3) + F.interpolate(p4, size=x3.shape[-2:], mode="nearest"))
        p2 = self.fpn2(self.lat2(x2) + F.interpolate(p3, size=x2.shape[-2:], mode="nearest"))
        p2 = self.triplet(p2)

        det_logits = self.det_head(p2)

        roi = self.pool(p2)
        feat = self.rec_pre(roi)
        b, c, h, w = feat.shape
        seq = feat.permute(0, 2, 1, 3).contiguous().view(b, h, c * w)
        seq, _ = self.rnn(seq)
        rec_logits = self.cls(seq)
        return det_logits, rec_logits


def _find(batch, key, default=None):
    if isinstance(batch, dict):
        if key in batch:
            return batch[key]
        for k, v in batch.items():
            if isinstance(k, str) and k.lower() == key.lower():
                return v
    return default


def _to_device(x, device):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (list, tuple)):
        ts = [t for t in x if torch.is_tensor(t)]
        if not ts:
            return None
        if len(ts) == 1:
            return ts[0].to(device)
        try:
            return torch.stack(ts).to(device)
        except Exception:
            return ts[0].to(device)
    return None


def unpack_batch(batch, device):
    if isinstance(batch, dict):
        img = _find(batch, "image")
        if img is None:
            img = _find(batch, "images")
        det = _find(batch, "mask")
        if det is None:
            det = _find(batch, "text_mask")
        if det is None:
            det = _find(batch, "heatmap")
        rec = _find(batch, "labels")
        if rec is None:
            rec = _find(batch, "text")
        if rec is None:
            rec = _find(batch, "tokens")
    elif isinstance(batch, (list, tuple)):
        img = batch[0]
        det = batch[1] if len(batch) > 1 else None
        rec = batch[2] if len(batch) > 2 else None
    else:
        raise TypeError("Unsupported batch format")
    return _to_device(img, device), _to_device(det, device), _to_device(rec, device)


def detection_loss(logits, target):
    if target is None:
        return logits.mean() * 0.0
    if target.ndim == 3:
        target = target.unsqueeze(1)
    target = target.float()
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="nearest")
    prob = torch.sigmoid(logits)
    pt = prob * target + (1 - prob) * (1 - target)
    w = 0.35 * target + 0.65 * (1 - target)
    focal = ((1 - pt) ** 2) * F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (w * focal).mean()


def recognition_loss(logits, target):
    if target is None:
        return logits.mean() * 0.0
    if isinstance(target, (list, tuple)):
        ts = [t for t in target if torch.is_tensor(t)]
        if not ts:
            return logits.mean() * 0.0
        target = ts[0]
    if target.ndim == 1:
        target = target.unsqueeze(0)
    if target.dtype != torch.long:
        target = target.long()
    b, t, _ = logits.shape
    if target.size(0) != b:
        if target.size(0) == 1:
            target = target.expand(b, -1)
        else:
            target = target[:b]
    if target.size(1) != t:
        target = F.interpolate(target.unsqueeze(1).float(), size=t, mode="nearest").squeeze(1).long()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = make_dataloader(split="train")
    model = DetectorOCR().to(device)
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    start = time.time()

    model.train()
    while time.time() - start < 285:
        for batch in train_loader:
            if time.time() - start >= 285:
                break
            imgs, det_t, rec_t = unpack_batch(batch, device)
            if imgs is None:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                det_logits, rec_logits = model(imgs)
                loss = detection_loss(det_logits, det_t) + 0.8 * recognition_loss(rec_logits, rec_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    model.eval()
    with torch.no_grad():
        metrics = evaluate(model)
    val_bpb = float(metrics["val_bpb"]) if isinstance(metrics, dict) and "val_bpb" in metrics else float(metrics)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    print(f"val_bpb: {val_bpb:.6f}")
    print(f"peak_vram_mb: {peak:.1f}")


if __name__ == "__main__":
    main()