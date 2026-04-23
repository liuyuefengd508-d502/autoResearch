import torch
import torch.nn as nn
import torch.nn.functional as F

# 假设来自 prepare.py 的 NUM_CLASSES 为固定值，你可以在主调脚本中修改或覆盖
from prepare import NUM_CLASSES


class AsymConvBlock(nn.Module):
    """非对称卷积块：将 3x3 卷积拆解为 7x1 和 1x3，完美契合蒙古文“垂直且细长”的笔画特征"""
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
    """
    轻量级垂直空间变换网络 (Vertical-TPS-Lite):
    逐行预测水平偏移量（Horizontal Shift），专门针对竖排蒙古文的倾斜与弯曲进行几何矫正，运算量极小。
    """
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
        # 逐行的水平偏移量
        off = self.loc(x).mean(dim=3, keepdim=True).tanh() * 0.25  
        yy = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, h, 1, 1).expand(b, h, w, 1)
        xx = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, w, 1).expand(b, h, w, 1)
        grid = torch.cat([xx + off.permute(0, 2, 3, 1).expand(b, h, w, 1), yy], dim=3)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return x + warped


class VerticalBiTrackAttention(nn.Module):
    """双轨注意力机制 (Bi-Track Attention): 解耦横向与纵向的特征提取，捕捉竖排文本的长距离依赖"""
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
        self.mix = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1), nn.Sigmoid(),
        )
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h_ctx = self.h_path(x.mean(dim=3)).unsqueeze(-1)
        w_ctx = self.w_path(x.mean(dim=2)).unsqueeze(-2)
        h_feat = x * (1.0 + h_ctx)
        w_feat = x * (1.0 + w_ctx)
        gate = self.mix(torch.cat([x, h_feat, w_feat], dim=1))
        out = x + gate * (0.5 * (h_feat + w_feat) - x)
        return self.act(self.proj(out) + x)


class StripPooling(nn.Module):
    """条状池化 (Strip Pooling): 将宽度方向压缩，保留高度方向，为序列解码做准备"""
    def __init__(self, c):
        super().__init__()
        h = max(c // 2, 16)
        self.attn = nn.Sequential(
            nn.Conv2d(c, h, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(h, 1, 1),
        )

    def forward(self, x):
        a = torch.softmax(self.attn(x), dim=3)
        avg = (x * a).sum(dim=3)
        mx = x.amax(dim=3)
        return (0.5 * (avg + mx)).permute(0, 2, 1)  # B, H, C


class CRNNRecognizer(nn.Module):
    """标准的 CRNN 解码器"""
    def __init__(self, c, hidden=160):
        super().__init__()
        self.rnn = nn.LSTM(c, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        y, _ = self.rnn(x)
        return self.fc(y)


class VerticalMongolianOCR(nn.Module):
    """
    SOTA 端到端竖排蒙古文 OCR 模型
    由 Auto-NAS 演化平台自动发现的最优架构。
    """
    def __init__(self, base=40):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, base, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            AsymConvBlock(base, base),
        )
        
        # 编码器级联
        self.stage2 = nn.Sequential(AsymConvBlock(base, base * 2, stride=2), AsymConvBlock(base * 2, base * 2))
        self.stage3 = nn.Sequential(AsymConvBlock(base * 2, base * 4, stride=2), AsymConvBlock(base * 4, base * 4))
        self.stage4 = nn.Sequential(AsymConvBlock(base * 4, base * 6, stride=2), AsymConvBlock(base * 6, base * 6))

        # 特征金字塔 (FPN) 侧向连接
        c = base * 2
        self.lat2 = nn.Conv2d(base * 2, c, 1)
        self.lat3 = nn.Conv2d(base * 4, c, 1)
        self.lat4 = nn.Conv2d(base * 6, c, 1)
        self.out2 = AsymConvBlock(c, c)
        self.out3 = AsymConvBlock(c, c)
        self.out4 = AsymConvBlock(c, c)
        self.fuse = AsymConvBlock(c, c)

        # 检测头
        self.det_head = nn.Sequential(AsymConvBlock(c, c), nn.Conv2d(c, 1, 1))
        
        # 识别分支前置投影
        self.rec_proj = nn.Sequential(
            AsymConvBlock(c, c),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        
        # SOTA 特效模块组合
        self.vstn = VerticalTPSLite(c)
        self.bi_attn = VerticalBiTrackAttention(c)
        self.pool = StripPooling(c)
        self.recognizer = CRNNRecognizer(c)

    def forward(self, x):
        # 骨干网络特征提取
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        # 特征金字塔融合
        p4 = self.out4(self.lat4(c4))
        p3 = self.out3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
        p2 = self.out2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest"))
        fused = self.fuse(
            p2
            + F.interpolate(p3, size=p2.shape[-2:], mode="nearest")
            + F.interpolate(p4, size=p2.shape[-2:], mode="nearest")
        )

        # 分支预测
        det_logits = self.det_head(fused)
        
        # 识别分支经过 V-TPS -> Bi-Track Attn -> StripPool -> CRNN
        rec_feat = self.bi_attn(self.vstn(self.rec_proj(fused)))
        rec_logits = self.recognizer(self.pool(rec_feat))
        
        return det_logits, rec_logits
