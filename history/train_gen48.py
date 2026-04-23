```python
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from prepare import make_dataloader, NUM_CLASSES, evaluate


class AsymConvBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.v = nn.Conv2d(in_c, out_c, (7, 1), stride=stride, padding=(3, 0), bias=False)
        self.h = nn.Conv2d(out_c, out_c, (1, 3), padding=(0, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Identity() if in_c == out_c and stride == 1 else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c)
        )

    def forward(self, x):
        y = F.relu(self.bn1(self.v(x)), inplace=False)
        y = self.bn2(self.h(y))
        return F.relu(y + self.skip(x), inplace=False)


class VerticalBiTrackAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.h_path = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 7, padding=3, groups=h, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, c, 1), nn.Sigmoid()
        )
        self.w_path = nn.Sequential(
            nn.Conv1d(c, h, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, h, 7, padding=3, groups=h, bias=False), nn.ReLU(inplace=True),
            nn.Conv1d(h, c, 1), nn.Sigmoid()
        )
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        h_ctx = self.h_path(x.mean(dim=3)).unsqueeze(-1)
        w_ctx = self.w_path(x.mean(dim=2)).unsqueeze(-2)
        y = x * (1.0 + 0.5 * h_ctx + 0.5 * w_ctx)
        return F.relu(self.proj(y) + x, inplace=False)


class VerticalStrokePyramid(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.k5 = nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c, bias=False)
        self.k9 = nn.Conv2d(c, c, (9, 1), padding=(4, 0), groups=c, bias=False)
        self.k13 = nn.Conv2d(c, c, (13, 1), padding=(6, 0), groups=c, bias=False)
        self.mix = nn.Sequential(nn.Conv2d(c * 3, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x):
        y = self.pre(x)
        return x + self.mix(torch.cat([self.k5(y), self.k9(y), self.k13(y)], dim=1))


class VerticalStripSTN(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        self.loc = nn.Sequential(
            nn.Conv2d(c, h, (9, 1), padding=(4, 0), bias=False),
            nn.BatchNorm2d(h), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((8, 4))
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(h * 32, h), nn.ReLU(inplace=True), nn.Linear(h, 6))
        nn.init.zeros_(self.fc[-1].weight)
        self.fc[-1].bias.data.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0], dtype=torch.float))

    def forward(self, x):
        theta = self.fc(self.loc(x)).view(-1, 2, 3)
        theta = theta.clone()
        theta[:, 0, 1] *= 0.15
        theta[:, 1, 0] *= 0.15
        theta[:, :, 2] *= 0.2
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class VerticalFlowAlign(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = max(16, c // 2)
        g = max(1, h // 8)
        self.enc = nn.Sequential(
            nn.Conv2d(c, h, (9, 1), padding=(4, 0), bias=False),
            nn.BatchNorm2d(h), nn.ReLU(inplace=True),
            nn.Conv2d(h, h, (5, 3), padding=(2, 1), groups=g, bias=False),
            nn.ReLU(inplace=True),
        )
        self.flow = nn.Conv2d(h, 2, 1)
        self.mask = nn.Sequential(nn.Conv2d(h, c, 1, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, _, h, w = x.shape
        f = self.enc(x)
        flow = self.flow(f).tanh() * x.new_tensor([0.05, 0.16]).view(1, 2, 1, 1)
        yy = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid = torch.stack([xx, yy], dim=-1) + flow.permute(0, 2, 3, 1)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return x + self.mask(f) * (warped - x)


class VerticalSeamAttentionPool(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=max(1, c // 8), bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, 1, 1)
        )
        self.ctx = nn.Sequential(
            nn.Conv1d(c, c, 9, padding=4, groups=max(1, c // 8), bias=False),
            nn.ReLU(inplace=True), nn.Conv1d(c, c,