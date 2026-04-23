import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from prepare import make_dataloader, NUM_CLASSES, evaluate


class AsymConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=(7, 1), padding=(3, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

        self.skip = None
        if in_c != out_c:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        identity = x if self.skip is None else self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class TripletVerticalAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.hc_gate = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.wc_gate = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h_ctx = x.mean(dim=3, keepdim=True)
        h_attn = self.hc_gate(h_ctx)
        x_h = x * h_attn

        w_ctx = x.mean(dim=2, keepdim=True)
        w_attn = self.wc_gate(w_ctx)
        x_w = x * w_attn

        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        s_attn = self.spatial_gate(torch.cat([avg_map, max_map], dim=1))
        x_s = x * s_attn

        return (x_h + x_w + x_s) / 3.0


class VerticalStripSTN(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc_loc = nn.Sequential(
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 6),
        )

        with torch.no_grad():
            self.fc_loc[-1].weight.zero_()
            self.fc_loc[-1].bias.copy_(torch.tensor([1.0, 0.0, 0.0,
                                                     0.0, 1.0, 0.0]))

    def forward(self, x):
        xs = self.localization(x)
        xs = xs.flatten(1)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return x


class VerticalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, x):
        scores = self.attn(x)
        alpha = torch.softmax(scores, dim=1)
        return x * alpha


class HeightAwareStripPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.width_attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, feats):
        max_strip = feats.amax(dim=3)
        attn_logits = self.width_attn(feats)
        attn = torch.softmax(attn_logits, dim=3)
        avg_strip = (feats * attn).sum(dim=3)

        fusion_in = torch.cat([max_strip, avg_strip], dim=1).unsqueeze(-1)
        gate = self.mix_gate(fusion_in).squeeze(-1)

        fused = gate * max_strip + (1.0 - gate) * avg_strip
        return fused.permute(0, 2, 1)


class VerticalContextRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.local3 = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False)
        self.local7 = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.context_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        local = self.local3(x) + self.local7(x)
        local = self.pointwise(local)

        height_context = x.mean(dim=3, keepdim=True)
        context_gate = self.context_proj(height_context)

        out = local * context_gate + identity
        out = self.relu(self.out_bn(out))
        return out


class VerticalGlyphConsensusGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.global_branch = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(7, 1),
                padding=(6, 0),
                dilation=(2, 1),
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        local_feat = self.local_branch(x)
        global_feat = self.global_branch(x)

        gate = self.gate(torch.cat([local_feat, global_feat], dim=1))
        fused = gate * local_feat + (1.0 - gate) * global_feat
        out = self.out_proj(fused)
        return self.relu(out + x)


class VerticalAnisotropicPyramidFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.branch_v3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.branch_v9 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(9, 1), padding=(4, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.branch_h5 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.height_summary = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Conv2d(hidden, 3, kernel_size=1, bias=True)

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        b1 = self.branch_v3(x)
        b2 = self.branch_v9(x)
        b3 = self.branch_h5(x)

        height_ctx = x.mean(dim=3, keepdim=True).expand_as(x)
        gates = torch.softmax(self.gate(self.height_summary(height_ctx)), dim=1)

        fused = (
            gates[:, 0:1] * b1 +
            gates[:, 1:2] * b2 +
            gates[:, 2:3] * b3
        )
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalSequenceExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.seq = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.out_bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        seq = x.mean(dim=3)
        seq = self.pre(seq)
        gate = self.seq(seq).unsqueeze(-1)
        out = x * gate + identity
        out = self.relu(self.out_bn(out))
        return out


class VerticalStrokePathAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.vert_path = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(11, 1), padding=(5, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.horiz_path = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, kernel_size=1, bias=True),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        v = self.vert_path(x)
        h = self.horiz_path(x)

        pooled = torch.cat(
            [
                v.mean(dim=3, keepdim=True).expand_as(v),
                h.mean(dim=2, keepdim=True).expand_as(h),
            ],
            dim=1,
        )
        gates = torch.softmax(self.gate(pooled), dim=1)

        fused = gates[:, 0:1] * v + gates[:, 1:2] * h
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalBaselineAwareModulation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.seq_proj = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.seq_context = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gate_head = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = x.mean(dim=3)
        seq = self.seq_proj(seq)
        seq = self.seq_context(seq)

        gate = self.gate_head(seq).unsqueeze(-1)
        modulated = x * gate

        offset = self.offset_head(seq).squeeze(1)
        max_shift = 2.0 / max(h - 1, 1)
        dy = offset * max_shift

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)

        grid_y = (yy + dy.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([xx, grid_y], dim=-1)

        warped = F.grid_sample(modulated, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = self.out_proj(warped)
        return self.relu(out + identity)


class VerticalCharacterBoundaryGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local_diff = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.context = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False)

        self.boundary_head = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        seq = x.mean(dim=3)
        seq = self.pre(seq)

        local = self.local_diff(seq)
        context = self.context(seq)
        merged = torch.cat([local, context], dim=1)

        boundary = self.boundary_head(merged).unsqueeze(1)
        ch_gate = self.channel_gate(merged).unsqueeze(-1)

        enhanced = x * (1.0 + boundary * ch_gate)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalColumnMixingGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.width_context = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gate_head = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq_w = x.mean(dim=2)
        seq_w = self.pre(seq_w)
        seq_w = self.width_context(seq_w)

        gate = self.gate_head(seq_w).unsqueeze(2)
        modulated = x * gate

        offset = self.offset_head(seq_w).squeeze(1)
        max_shift = 2.0 / max(w - 1, 1)
        dx = offset * max_shift

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)

        grid_x = (xx + dx.unsqueeze(1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        warped = F.grid_sample(modulated, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = self.out_proj(warped)
        return self.relu(out + identity)


class VerticalReadingOrderGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hidden, hidden, bidirectional=True, batch_first=True)
        self.gate_head = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Sigmoid(),
        )
        self.det_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        seq = x.mean(dim=3)
        seq = self.pre(seq).permute(0, 2, 1)
        seq_ctx, _ = self.gru(seq)

        feat_gate = self.gate_head(seq_ctx).permute(0, 2, 1).unsqueeze(-1)
        det_prior = self.det_head(seq_ctx).permute(0, 2, 1).unsqueeze(-1)

        enhanced = x * (1.0 + feat_gate) * (1.0 + det_prior)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalRibbonTokenMixer(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        token_dim = channels
        hidden = max(channels // 4, 16)

        self.width_score = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        self.norm1 = nn.LayerNorm(token_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        width_logits = self.width_score(x)
        width_attn = torch.softmax(width_logits, dim=3)
        tokens = (x * width_attn).sum(dim=3).permute(0, 2, 1)

        attn_in = self.norm1(tokens)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        tokens = tokens + attn_out

        ffn_in = self.norm2(tokens)
        tokens = tokens + self.ffn(ffn_in)

        gate = self.gate(tokens).permute(0, 2, 1).unsqueeze(-1)
        out = x * (1.0 + gate)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalCurvatureAdaptiveGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.context = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.gate_head = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = x.mean(dim=3)
        seq = self.pre(seq)
        seq = self.context(seq)

        gate = self.gate_head(seq).unsqueeze(-1)
        modulated = x * gate

        offset = self.offset_head(seq).squeeze(1)
        max_shift = 2.0 / max(w - 1, 1)
        dx = offset * max_shift

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)

        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        warped = F.grid_sample(modulated, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = self.out_proj(warped)
        return self.relu(out + identity)


class VerticalLigatureBridgeGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.local_vert = nn.Conv2d(
            channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False
        )
        self.long_vert = nn.Conv2d(
            channels, channels, kernel_size=(11, 1), padding=(5, 0), groups=channels, bias=False
        )
        self.horiz_support = nn.Conv2d(
            channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False
        )

        self.bridge_gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_confidence = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=(7, 1), padding=(3, 0), bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        local_feat = self.local_vert(x)
        long_feat = self.long_vert(x)
        horiz_feat = self.horiz_support(x)

        merged = torch.cat([local_feat, long_feat, horiz_feat], dim=1)
        gate = self.bridge_gate(merged)
        row_gate = self.row_confidence(merged)

        bridge = long_feat - local_feat
        support = local_feat + horiz_feat

        fused = support + gate * row_gate * bridge
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalRowColumnDecoupledGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.row_ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.row_gate = nn.Conv1d(hidden, channels, kernel_size=1, bias=True)

        self.col_pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_gate = nn.Conv1d(hidden, channels, kernel_size=1, bias=True)

        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        row_seq = self.row_ctx(self.row_pre(x.mean(dim=3)))
        row_map = self.row_gate(row_seq).unsqueeze(-1)

        col_seq = self.col_ctx(self.col_pre(x.mean(dim=2)))
        col_map = self.col_gate(col_seq).unsqueeze(2)

        row_broadcast = row_map.expand(-1, -1, -1, x.size(3))
        col_broadcast = col_map.expand(-1, -1, x.size(2), -1)

        gate = self.fuse(torch.cat([row_broadcast, col_broadcast], dim=1))
        out = x * (1.0 + gate)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalRoIPrototypeGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.proto_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.row_proj = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        weights = det_prob.clamp_min(1e-4)
        norm = weights.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        proto = (x * weights).sum(dim=(2, 3), keepdim=True) / norm
        proto = self.proto_proj(proto).expand_as(x)

        row_prior = det_prob.mean(dim=3, keepdim=True)
        row_prior = self.row_proj(row_prior).expand_as(x)

        gate = self.gate(torch.cat([proto, row_prior], dim=1))
        enhanced = x * (1.0 + gate) + gate * proto

        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalScriptPriorGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.col_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        row_seq = self.row_encoder(x.mean(dim=3))
        col_seq = self.col_encoder(x.mean(dim=2))

        row_map = self.row_gate(row_seq).unsqueeze(-1).expand(-1, -1, x.size(2), x.size(3))
        col_map = self.col_gate(col_seq).unsqueeze(2).expand(-1, -1, x.size(2), x.size(3))

        prior = self.fuse(torch.cat([row_map, col_map], dim=1))
        out = x * (1.0 + prior)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalInkDensityBalancer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.energy = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=(7, 1), padding=(3, 0), bias=True),
            nn.Sigmoid(),
        )

        self.seq = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        energy_map = self.energy(x)
        row_density = energy_map.mean(dim=3)
        density_ctx = self.seq(row_density)
        balance_gate = self.gate(density_ctx).unsqueeze(-1)

        enhanced = x * (1.0 + balance_gate * (1.0 - energy_map))
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalInterlineContrastGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local_ctx = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.broad_ctx = nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False)

        self.gate = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        seq = x.mean(dim=3)
        seq = self.pre(seq)

        local = self.local_ctx(seq)
        broad = self.broad_ctx(seq)
        contrast = torch.abs(local - broad)

        gate_in = torch.cat([seq, local, contrast], dim=1)
        gain = self.gate(gate_in).unsqueeze(-1)

        enhanced = x * (1.0 + gain)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalDecoderFeedbackGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.pool = HeightAwareStripPooling(channels)
        self.gru = nn.GRU(channels, hidden, bidirectional=True, batch_first=True)

        self.feat_gate = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Sigmoid(),
        )
        self.row_prior = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x)
        seq_ctx, _ = self.gru(seq)

        gate_map = self.feat_gate(seq_ctx).permute(0, 2, 1).unsqueeze(-1).expand(b, c, h, w)
        row_map = self.row_prior(seq_ctx).permute(0, 2, 1).unsqueeze(-1).expand(b, 1, h, w)

        fused_gate = self.fuse(torch.cat([gate_map, row_map], dim=1))
        out = x * (1.0 + fused_gate) + gate_map * x
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalConfidenceCalibrationGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(9, 1), padding=(4, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_encoder = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.ReLU(inplace=True),
        )

        self.feat_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv2d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        row_prior = det_prob.mean(dim=3, keepdim=True)
        row_prior = self.row_encoder(row_prior).expand(-1, -1, x.size(2), x.size(3))

        col_prior = det_prob.mean(dim=2, keepdim=True)
        col_prior = self.col_encoder(col_prior).expand(-1, -1, x.size(2), x.size(3))

        feat_ctx = self.feat_proj(x)
        gate = self.gate(torch.cat([feat_ctx, row_prior, col_prior], dim=1))

        out = x * (1.0 + gate)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalStrokeEnergyRouter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.vert_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(9, 1), padding=(4, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.horiz_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.mixed_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(5, 3), padding=(2, 1), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.router = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 3, kernel_size=1, bias=True),
        )

        self.textness = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        v = self.vert_branch(x)
        h = self.horiz_branch(x)
        m = self.mixed_branch(x)

        routes = torch.softmax(self.router(torch.cat([v, h, m], dim=1)), dim=1)
        routed = routes[:, 0:1] * v + routes[:, 1:2] * h + routes[:, 2:3] * m

        v_energy = v.abs().mean(dim=1, keepdim=True)
        h_energy = h.abs().mean(dim=1, keepdim=True)
        text_prior = self.textness(torch.cat([v_energy, v_energy - h_energy], dim=1))

        out = self.out_proj(torch.cat([x * (1.0 + text_prior) + routed, text_prior], dim=1))
        return self.relu(out + identity)


class VerticalSelfDistilledTextGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_smoother = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(11, 1), padding=(5, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_smoother = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(1, 7), padding=(0, 3), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.ReLU(inplace=True),
        )
        self.feat_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        row_prior = self.row_smoother(det_prob.mean(dim=3, keepdim=True)).expand(-1, -1, x.size(2), x.size(3))
        col_prior = self.col_smoother(det_prob.mean(dim=2, keepdim=True)).expand(-1, -1, x.size(2), x.size(3))

        vert_edge = torch.abs(det_prob[:, :, 1:, :] - det_prob[:, :, :-1, :])
        vert_edge = F.pad(vert_edge, (0, 0, 0, 1))
        horiz_edge = torch.abs(det_prob[:, :, :, 1:] - det_prob[:, :, :, :-1])
        horiz_edge = F.pad(horiz_edge, (0, 1, 0, 0))
        edge_prior = (vert_edge + 0.5 * horiz_edge).expand(-1, row_prior.size(1), -1, -1)

        feat_ctx = self.feat_proj(x)
        gate = self.fuse(torch.cat([feat_ctx, row_prior, col_prior, edge_prior], dim=1))

        out = x * (1.0 + gate)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalWidthAdaptiveKernelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        def branch(kernel_w):
            pad_w = kernel_w // 2
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(7, kernel_w),
                    padding=(3, pad_w),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        self.branch_narrow = branch(1)
        self.branch_medium = branch(3)
        self.branch_wide = branch(5)

        self.width_energy = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.width_encoder = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        b1 = self.branch_narrow(x)
        b2 = self.branch_medium(x)
        b3 = self.branch_wide(x)

        width_prob = self.width_energy(x)
        row_width_profile = width_prob.mean(dim=3)
        row_ctx = self.width_encoder(row_width_profile)
        gates = torch.softmax(self.gate(row_ctx), dim=1).unsqueeze(-1)

        fused = (
            gates[:, 0:1] * b1 +
            gates[:, 1:2] * b2 +
            gates[:, 2:3] * b3
        )
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalLineIntegrityGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.short_ctx = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=17, padding=8, groups=hidden, bias=False)

        self.integrity_head = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        seq = x.mean(dim=3)
        seq = self.pre(seq)

        short = self.short_ctx(seq)
        long = self.long_ctx(seq)
        merged = torch.cat([short, long], dim=1)

        integrity = self.integrity_head(merged).unsqueeze(1)
        ch_gate = self.channel_gate(merged).unsqueeze(-1)

        enhanced = x * (1.0 + integrity * ch_gate) + x * integrity
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalDynamicReadingLens(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        def lens(kernel_h):
            pad_h = kernel_h // 2
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(kernel_h, 1),
                    padding=(pad_h, 0),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        self.lens_short = lens(3)
        self.lens_mid = lens(7)
        self.lens_long = lens(15)

        self.row_summary = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.route = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        s = self.lens_short(x)
        m = self.lens_mid(x)
        l = self.lens_long(x)

        row_seq = x.mean(dim=3)
        row_ctx = self.row_summary(row_seq)

        routes = torch.softmax(self.route(row_ctx), dim=1).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        fused = (
            routes[:, 0:1] * s +
            routes[:, 1:2] * m +
            routes[:, 2:3] * l
        )

        out = self.out_proj(fused * ch_gate)
        return self.relu(out + identity)


class VerticalSemanticBridgeGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.short_ctx = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False)

        self.semantic_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_prior = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        seq = self.pre(seq)
        short = self.short_ctx(seq)
        long = self.long_ctx(seq)
        merged = torch.cat([short, long], dim=1)

        gate = self.semantic_gate(merged).unsqueeze(-1).expand(b, c, h, w)
        row_prior = self.row_prior(merged).unsqueeze(-1).expand(b, 1, h, w)

        enhanced = x * (1.0 + gate) + x * row_prior
        out = self.out_proj(torch.cat([enhanced, row_prior], dim=1))
        return self.relu(out + identity)


class VerticalBoundaryConsensusRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.feat_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.row_continuity = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(9, 1), padding=(4, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.ReLU(inplace=True),
        )
        self.boundary_encoder = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        feat_ctx = self.feat_proj(x)

        row_prob = det_prob.mean(dim=3, keepdim=True)
        continuity = self.row_continuity(row_prob).expand(-1, -1, x.size(2), x.size(3))

        row_boundary = torch.abs(row_prob[:, :, 1:, :] - row_prob[:, :, :-1, :])
        row_boundary = F.pad(row_boundary, (0, 0, 0, 1))
        boundary = self.boundary_encoder(row_boundary).expand(-1, -1, x.size(2), x.size(3))

        gate = self.gate(torch.cat([feat_ctx, continuity, boundary], dim=1))
        out = x * (1.0 + gate) + gate * (continuity - boundary)
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalStrokeContinuityBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.transition_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        row_seq = x.mean(dim=3)
        row_ctx = self.row_encoder(row_seq)

        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        transition = self.transition_head(row_ctx).unsqueeze(-1)

        row_diff = torch.abs(row_seq[:, :, 1:] - row_seq[:, :, :-1]).mean(dim=1, keepdim=True)
        row_diff = F.pad(row_diff, (0, 1))
        row_diff = row_diff.unsqueeze(-1)

        continuity_map = transition.expand(b, 1, h, w) * (1.0 + row_diff.expand(b, 1, h, w))
        enhanced = x * (1.0 + ch_gate) + x * continuity_map

        out = self.refine(torch.cat([enhanced, continuity_map], dim=1))
        return self.relu(out + identity)


class VerticalLineShapeAdapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        row_seq = x.mean(dim=3)
        row_ctx = self.row_encoder(row_seq)

        row_gate = self.row_gate(row_ctx).unsqueeze(-1)
        offset = self.offset_head(row_ctx).squeeze(1)

        max_shift = 2.0 / max(w - 1, 1)
        dx = offset * (2.5 * max_shift)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)

        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        warped = F.grid_sample(x * (1.0 + row_gate), grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = self.out_proj(warped)
        return self.relu(out + identity)


class VerticalReadingAxisMemory(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hidden, hidden, bidirectional=True, batch_first=True)
        self.row_gate = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Sigmoid(),
        )
        self.row_bias = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Tanh(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x)
        seq = self.pre(seq)
        seq_ctx, _ = self.gru(seq)

        gate = self.row_gate(seq_ctx).permute(0, 2, 1).unsqueeze(-1)
        bias = self.row_bias(seq_ctx).permute(0, 2, 1).unsqueeze(-1)

        enhanced = x * (1.0 + gate) + bias.expand(b, c, h, w)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalColumnarDeformBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.mix_head = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def _sample(self, x, dx):
        b, c, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        row_seq = x.mean(dim=3)
        row_ctx = self.row_encoder(row_seq)

        max_shift = 2.0 / max(w - 1, 1)
        base_dx = self.offset_head(row_ctx).squeeze(1) * (1.5 * max_shift)

        mix = torch.softmax(self.mix_head(row_ctx), dim=1).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        left = self._sample(x, base_dx - max_shift)
        center = self._sample(x, base_dx)
        right = self._sample(x, base_dx + max_shift)

        fused = (
            mix[:, 0:1] * left +
            mix[:, 1:2] * center +
            mix[:, 2:3] * right
        )
        fused = fused * (1.0 + ch_gate)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalSalienceRouteGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.salience_head = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=(9, 1), padding=(4, 0), bias=True),
            nn.Sigmoid(),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.route = nn.Conv1d(hidden, 2, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        salience = self.salience_head(x)
        row_salience = salience.mean(dim=3)

        boundary = torch.abs(row_salience[:, :, 1:] - row_salience[:, :, :-1])
        boundary = F.pad(boundary, (0, 1))

        row_stats = torch.cat([row_salience, boundary], dim=1)
        row_ctx = self.row_encoder(row_stats)

        routes = torch.softmax(self.route(row_ctx), dim=1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        row_prior = (
            routes[:, 0:1] * row_salience.unsqueeze(-1) +
            routes[:, 1:2] * boundary.unsqueeze(-1)
        ).expand(b, 1, h, w)

        enhanced = x * (1.0 + ch_gate) + x * row_prior
        out = self.out_proj(torch.cat([enhanced, row_prior], dim=1))
        return self.relu(out + identity)


class VerticalLigatureLengthModulator(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        def branch(kernel_h):
            pad_h = kernel_h // 2
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(kernel_h, 1),
                    padding=(pad_h, 0),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        self.short_branch = branch(3)
        self.mid_branch = branch(9)
        self.long_branch = branch(17)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.route_head = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        s = self.short_branch(x)
        m = self.mid_branch(x)
        l = self.long_branch(x)

        row_seq = x.mean(dim=3)
        row_ctx = self.row_encoder(row_seq)

        routes = torch.softmax(self.route_head(row_ctx), dim=1).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        fused = (
            routes[:, 0:1] * s +
            routes[:, 1:2] * m +
            routes[:, 2:3] * l
        )
        fused = fused * (1.0 + ch_gate)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalStrokeLandmarkBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_landmark = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=(13, 1), padding=(6, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, kernel_size=1, bias=True),
        )

        self.feat_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv2d(hidden + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        row_prob = det_prob.mean(dim=3, keepdim=True)
        landmark_logits = self.row_landmark(row_prob)
        landmark_weight = torch.softmax(landmark_logits, dim=1)

        center_prior = landmark_weight[:, 0:1].expand(-1, -1, x.size(2), x.size(3))
        boundary_prior = landmark_weight[:, 1:2].expand(-1, -1, x.size(2), x.size(3))
        landmark_map = torch.cat([center_prior, boundary_prior], dim=1)

        feat_ctx = self.feat_proj(x)
        gate = self.gate(torch.cat([feat_ctx, landmark_map], dim=1))

        enhanced = x * (1.0 + gate * (1.0 + center_prior - 0.5 * boundary_prior))
        out = self.out_proj(torch.cat([enhanced, landmark_map], dim=1))
        return self.relu(out + identity)


class VerticalReadingGuideBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.pool = HeightAwareStripPooling(channels)
        self.seq_proj = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hidden, hidden, bidirectional=True, batch_first=True)

        self.row_prior = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x)
        seq = self.seq_proj(seq)
        seq_ctx, _ = self.gru(seq)

        row_map = self.row_prior(seq_ctx).permute(0, 2, 1).unsqueeze(-1).expand(b, 1, h, w)
        ch_gate = self.channel_gate(seq_ctx).permute(0, 2, 1).unsqueeze(-1)

        enhanced = x * (1.0 + ch_gate) + x * row_map
        out = self.out_proj(torch.cat([enhanced, row_map], dim=1))
        return self.relu(out + identity)


class VerticalContrastiveRibbonBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 32)

        self.pool = HeightAwareStripPooling(channels)

        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.short_ctx = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False)

        self.boundary_head = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 3, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        base = self.pre(seq)

        short = self.short_ctx(base)
        long = self.long_ctx(base)

        first_diff = torch.abs(base[:, :, 1:] - base[:, :, :-1])
        first_diff = F.pad(first_diff, (0, 1))
        second_diff = torch.abs(first_diff[:, :, 1:] - first_diff[:, :, :-1])
        second_diff = F.pad(second_diff, (0, 1))

        merged = torch.cat([short + first_diff, long + second_diff, torch.abs(short - long)], dim=1)

        boundary = self.boundary_head(merged).unsqueeze(-1).expand(b, 1, h, w)
        ch_gate = self.channel_gate(merged).unsqueeze(-1)

        enhanced = x * (1.0 + ch_gate) + x * boundary
        out = self.out_proj(torch.cat([enhanced, boundary], dim=1))
        return self.relu(out + identity)


class VerticalRowLandmarkFlow(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_feat = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.gate_head = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        feat_seq = x.mean(dim=3)
        row_prob = det_prob.mean(dim=3)
        row_boundary = torch.abs(row_prob[:, :, 1:] - row_prob[:, :, :-1])
        row_boundary = F.pad(row_boundary, (0, 1))

        row_in = torch.cat([feat_seq, row_prob, row_boundary], dim=1)
        row_ctx = self.row_feat(row_in)

        gate = self.gate_head(row_ctx).unsqueeze(-1)
        row_conf = self.row_conf(row_ctx).unsqueeze(-1)

        max_shift = 2.0 / max(w - 1, 1)
        dx = self.offset_head(row_ctx).squeeze(1) * (2.0 * max_shift)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        aligned = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        fused = x + row_conf.expand(b, 1, h, w) * (aligned * (1.0 + gate) - x)

        out = self.out_proj(torch.cat([fused, row_conf.expand(b, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalCrossScaleRoIAlignGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.lowres = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.main_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.ctx_proj = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.col_gate = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv2d(hidden * 2 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x

        ctx = self.lowres(x)
        ctx = F.interpolate(ctx, size=x.shape[-2:], mode="bilinear", align_corners=False)

        main_h = self.main_proj(x)
        ctx_h = self.ctx_proj(ctx)

        det_row = det_prob.mean(dim=3, keepdim=True).expand(-1, -1, x.size(2), x.size(3))
        det_col = det_prob.mean(dim=2, keepdim=True).expand(-1, -1, x.size(2), x.size(3))

        row_mix = self.row_gate(torch.cat([main_h + ctx_h, det_row], dim=1))
        col_mix = self.col_gate(torch.cat([main_h * ctx_h, det_col], dim=1))

        spatial_mix = row_mix * col_mix
        ch_mix = self.channel_gate(torch.cat([main_h, ctx_h, spatial_mix], dim=1))

        fused = x + spatial_mix * ch_mix * (ctx - x)
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalMonotonicGuideSTN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 16)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.step_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.conf_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        row_feat = x.mean(dim=3)
        row_det = det_prob.mean(dim=3)
        row_ctx = self.row_encoder(torch.cat([row_feat, row_det], dim=1))

        step = self.step_head(row_ctx).squeeze(1)
        step = step - step.mean(dim=1, keepdim=True)
        max_shift = 2.0 / max(w - 1, 1)
        dx = torch.cumsum(step, dim=1)
        dx = dx / dx.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        dx = dx * (2.5 * max_shift)

        mix_gate = self.mix_gate(row_ctx).unsqueeze(-1)
        conf = self.conf_head(row_ctx).unsqueeze(-1)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        fused = x + conf.expand(b, 1, h, w) * ((warped * (1.0 + mix_gate)) - x)

        out = self.out_proj(torch.cat([fused, conf.expand(b, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalConsensusMemoryBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Linear(channels + 1, hidden),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(hidden, hidden, bidirectional=True, batch_first=True)

        self.channel_gate = nn.Sequential(
            nn.Linear(hidden * 2, channels),
            nn.Sigmoid(),
        )
        self.row_consensus = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x)
        det_row = det_prob.mean(dim=3).permute(0, 2, 1)
        seq_in = torch.cat([seq, det_row], dim=-1)

        mem_in = self.pre(seq_in)
        mem_out, _ = self.gru(mem_in)

        ch_gate = self.channel_gate(mem_out).permute(0, 2, 1).unsqueeze(-1).expand(b, c, h, w)
        row_prior = self.row_consensus(mem_out).permute(0, 2, 1).unsqueeze(-1).expand(b, 1, h, w)

        det_expand = det_row.permute(0, 2, 1).unsqueeze(-1).expand(b, 1, h, w)
        guide = 0.5 * row_prior + 0.5 * det_expand

        fused_gate = self.fuse(torch.cat([x * (1.0 + ch_gate), guide], dim=1))
        out = x * (1.0 + fused_gate) + guide * ch_gate
        out = self.out_proj(out)
        return self.relu(out + identity)


class VerticalDualPathRowColCTCGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 32)

        self.row_pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.row_ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.col_pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.col_ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.col_summary = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.row_prior = nn.Sequential(
            nn.Conv1d(hidden * 2 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 1, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        row_seq = x.mean(dim=3)
        row_feat = self.row_ctx(self.row_pre(row_seq))

        col_seq = x.mean(dim=2)
        col_feat = self.col_ctx(self.col_pre(col_seq))
        col_global = self.col_summary(col_feat).expand(-1, -1, h)

        det_row = det_prob.mean(dim=3)
        fusion = torch.cat([row_feat, col_global, det_row], dim=1)

        row_prior = self.row_prior(fusion).unsqueeze(-1).expand(b, 1, h, w)
        ch_gate = self.channel_gate(fusion).unsqueeze(-1)

        enhanced = x * (1.0 + ch_gate) + x * row_prior
        out = self.out_proj(torch.cat([enhanced, row_prior], dim=1))
        return self.relu(out + identity)


class VerticalGatedCTCPeakNormalizer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 32)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local_ctx = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False)

        self.row_gain = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 3, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        seq = self.pre(seq)

        local = self.local_ctx(seq)
        long = self.long_ctx(seq)

        novelty = torch.abs(seq[:, :, 1:] - seq[:, :, :-1])
        novelty = F.pad(novelty, (0, 1))

        fusion = torch.cat([local, long, novelty], dim=1)

        row_gain = self.row_gain(fusion).unsqueeze(-1).expand(b, 1, h, w)
        ch_gate = self.channel_gate(fusion).unsqueeze(-1)

        enhanced = x * (1.0 + ch_gate * row_gain) + x * row_gain
        out = self.out_proj(torch.cat([enhanced, row_gain], dim=1))
        return self.relu(out + identity)


class VerticalGlyphFlowAlignBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.step_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.mix = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_boundary = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_boundary = F.pad(det_boundary, (0, 1))

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_boundary], dim=1))

        step = self.step_head(row_ctx).squeeze(1)
        step = step - step.mean(dim=1, keepdim=True)

        max_shift = 2.0 / max(w - 1, 1)
        dx = torch.cumsum(step, dim=1)
        dx = dx / dx.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        dx = dx * (2.0 * max_shift)

        row_gate = self.row_gate(row_ctx).unsqueeze(-1)
        row_conf = self.row_conf(row_ctx).unsqueeze(-1)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        aligned = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        aligned = aligned * (1.0 + row_gate)

        conf_map = row_conf.expand(b, 1, h, w)
        mix = self.mix(torch.cat([x, aligned, conf_map], dim=1))

        fused = x + conf_map * mix * (aligned - x)
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalScriptAwareFeatureDenser(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pool = HeightAwareStripPooling(channels)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local_ctx = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False)

        self.row_support = nn.Sequential(
            nn.Conv1d(hidden * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 3, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.densify_gate = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        det_row = det_prob.mean(dim=3).permute(0, 2, 1)

        base = self.pre(torch.cat([seq, det_row], dim=1))
        local = self.local_ctx(base)
        long = self.long_ctx(base)

        instability = torch.abs(local - long)
        fusion = torch.cat([local, long, instability], dim=1)

        row_support = self.row_support(fusion)
        ch_gate = self.channel_gate(fusion).unsqueeze(-1)

        row_support_map = row_support.unsqueeze(-1).expand(b, 1, h, w)
        det_map = det_row.permute(0, 2, 1).unsqueeze(-1).expand(b, 1, h, w)
        uncertainty = (row_support_map - det_map).abs()

        densify = self.densify_gate(torch.cat([x * (1.0 + ch_gate), row_support_map, uncertainty], dim=1))
        enhanced = x + densify * row_support_map * (x * (1.0 + ch_gate) - x)

        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalBidirectionalRowAffinityBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.ctx = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.affinity = nn.Sequential(
            nn.Conv1d(hidden * 3 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden * 3 + 1, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_prior = nn.Sequential(
            nn.Conv1d(hidden * 3 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        det_row = det_prob.mean(dim=3).permute(0, 2, 1)

        base = self.pre(torch.cat([seq, det_row], dim=1))
        ctx = self.ctx(base)

        prev_ctx = F.pad(ctx[:, :, :-1], (1, 0))
        next_ctx = F.pad(ctx[:, :, 1:], (0, 1))

        diff_prev = torch.abs(ctx - prev_ctx)
        diff_next = torch.abs(ctx - next_ctx)

        det_boundary = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_boundary = F.pad(det_boundary, (1, 0))
        fusion = torch.cat([ctx, diff_prev, diff_next, det_boundary], dim=1)

        aff = self.affinity(fusion)
        aff_prev = aff[:, 0:1]
        aff_next = aff[:, 1:2]

        prev_feat = F.pad(seq[:, :, :-1], (1, 0))
        next_feat = F.pad(seq[:, :, 1:], (0, 1))

        propagated = seq + aff_prev * prev_feat + aff_next * next_feat
        propagated = propagated / (1.0 + aff_prev + aff_next).clamp_min(1.0)

        gate = self.row_gate(fusion).unsqueeze(-1)
        prior = self.row_prior(fusion).unsqueeze(-1).expand(b, 1, h, w)
        propagated_2d = propagated.unsqueeze(-1).expand(b, c, h, w)

        enhanced = x + prior * gate * (propagated_2d - x)
        out = self.out_proj(torch.cat([enhanced, prior], dim=1))
        return self.relu(out + identity)


class VerticalRoIWiseScriptConditioning(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.mix = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        row_occ = det_prob.mean(dim=3)
        row_delta = torch.abs(row_occ[:, :, 1:] - row_occ[:, :, :-1])
        row_delta = F.pad(row_delta, (0, 1))

        row_ctx = self.row_encoder(torch.cat([row_occ, row_delta], dim=1))

        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gate = self.row_gate(row_ctx).unsqueeze(-1)

        row_gate_2d = row_gate.expand(b, 1, h, w)
        det_row_2d = row_occ.unsqueeze(-1).expand(b, 1, h, w)

        fusion_gate = self.mix(torch.cat([x * (1.0 + ch_gate), row_gate_2d, det_row_2d], dim=1))
        enhanced = x + fusion_gate * row_gate_2d * (x * (1.0 + ch_gate) - x)

        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalDetectionRecognitionCoupler(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.det_encoder = nn.Sequential(
            nn.Conv1d(2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.feat_encoder = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.stability_gate = nn.Sequential(
            nn.Conv1d(hidden * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        det_ctx = self.det_encoder(torch.cat([det_row, det_delta], dim=1))
        feat_ctx = self.feat_encoder(x.mean(dim=3))
        fusion = torch.cat([feat_ctx, det_ctx], dim=1)

        row_gate = self.row_gate(fusion).unsqueeze(-1)
        ch_gate = self.channel_gate(fusion).unsqueeze(-1)
        stability = self.stability_gate(fusion).unsqueeze(-1)

        row_map = row_gate.expand(b, 1, h, w)
        stability_map = stability.expand(b, 1, h, w)

        det_row_2d = det_row.unsqueeze(-1).expand(b, 1, h, w)
        fuse_gate = self.fuse(torch.cat([x * (1.0 + ch_gate), row_map, det_row_2d], dim=1))

        enhanced = x + fuse_gate * (row_map + stability_map) * (x * (1.0 + ch_gate) - x)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalBlankSuppressionBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pool = HeightAwareStripPooling(channels)
        self.pre = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local_ctx = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.long_ctx = nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False)

        self.row_char_gate = nn.Sequential(
            nn.Conv1d(hidden * 3 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden * 3 + 1, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.suppress_gate = nn.Sequential(
            nn.Conv2d(channels + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        det_row = det_prob.mean(dim=3).permute(0, 2, 1)

        base = self.pre(torch.cat([seq, det_row], dim=1))
        local = self.local_ctx(base)
        long = self.long_ctx(base)

        novelty = torch.abs(base[:, :, 1:] - base[:, :, :-1])
        novelty = F.pad(novelty, (0, 1))

        det_transition = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_transition = F.pad(det_transition, (0, 1))

        fusion = torch.cat([local, long, novelty, det_transition], dim=1)

        row_char = self.row_char_gate(fusion).unsqueeze(-1).expand(b, 1, h, w)
        ch_gate = self.channel_gate(fusion).unsqueeze(-1)

        blank_prior = (1.0 - row_char) * (1.0 - det_row.unsqueeze(-1).expand(b, 1, h, w))
        suppress = self.suppress_gate(torch.cat([x * (1.0 + ch_gate), row_char, blank_prior], dim=1))

        enhanced = x + suppress * (row_char - 0.5 * blank_prior) * (x * (1.0 + ch_gate) - x)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalGlyphBoundarySTNBridge(nn.Module):
    """
    Single architectural mutation:
    A lightweight detection-aware row-wise rectification bridge for the
    recognition pathway.

    It predicts a smooth lateral drift field from:
    - row sequence features,
    - detection occupancy,
    - detection transitions.

    Then it softly warps the recognition ribbon along width while preserving
    the vertical reading axis as time. A boundary-sensitive confidence gate
    controls how much aligned evidence is fused back, making it suitable for
    connected vertical Mongolian glyph chains without heavy compute.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pool = HeightAwareStripPooling(channels)
        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.step_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        det_row = det_prob.mean(dim=3).permute(0, 2, 1)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        row_ctx = self.row_encoder(torch.cat([seq, det_row, det_delta], dim=1))

        step = self.step_head(row_ctx).squeeze(1)
        step = step - step.mean(dim=1, keepdim=True)

        max_shift = 2.0 / max(w - 1, 1)
        dx = torch.cumsum(step, dim=1)
        dx = dx / dx.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        dx = dx * (1.5 * max_shift)

        feat_gate = self.mix_gate(row_ctx).unsqueeze(-1)
        conf = self.row_conf(row_ctx).unsqueeze(-1)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + dx.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        aligned = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

        det_conf = (0.7 * det_row + 0.3 * (1.0 - det_delta)).unsqueeze(-1).expand(b, 1, h, w)
        conf_map = (conf.expand(b, 1, h, w) * det_conf).clamp(0.0, 1.0)

        fused = x + conf_map * ((aligned * (1.0 + feat_gate)) - x)
        out = self.out_proj(torch.cat([fused, conf_map], dim=1))
        return self.relu(out + identity)


class VerticalAlignedPrototypeMixer(nn.Module):
    """
    Elegant single mutation:
    detection-aware prototype mixing for the recognition pathway.

    It extracts a height-axis sequence using the existing vertical strip pooling,
    builds a text-focused prototype from confident detection rows, and then
    softly aligns each row token against this prototype through a lightweight
    content gate. This encourages consistent glyph identity over vertically
    connected Mongolian character chains while preserving the H axis as time.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pool = HeightAwareStripPooling(channels)
        self.seq_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.det_encoder = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.proto_gate = nn.Sequential(
            nn.Conv1d(channels + hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(channels * 3 + hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(channels + hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        seq = self.pool(x).permute(0, 2, 1)
        seq = self.seq_proj(seq)

        det_row = det_prob.mean(dim=3)
        det_ctx = self.det_encoder(det_row)

        weights = det_row.clamp_min(1e-4)
        proto = (seq * weights).sum(dim=2, keepdim=True) / weights.sum(dim=2, keepdim=True).clamp_min(1e-4)
        proto = proto.expand_as(seq)

        proto_gain = self.proto_gate(torch.cat([proto, det_ctx], dim=1))
        proto_enhanced = proto * proto_gain

        similarity = (seq * proto).sum(dim=1, keepdim=True) / (seq.norm(dim=1, keepdim=True) * proto.norm(dim=1, keepdim=True) + 1e-6)
        similarity = similarity.clamp(-1.0, 1.0)

        mix = self.mix_gate(torch.cat([seq, proto_enhanced, torch.abs(seq - proto), det_ctx], dim=1))
        row_conf = self.row_conf(torch.cat([seq * similarity, det_ctx], dim=1))

        fused_seq = seq + row_conf * mix * (proto_enhanced - seq)
        fused_map = fused_seq.unsqueeze(-1).expand(b, c, h, w)
        row_map = row_conf.unsqueeze(-1).expand(b, 1, h, w)

        out = self.out_proj(torch.cat([fused_map, row_map], dim=1))
        return self.relu(out + identity)


class VerticalBoundaryAwareSequenceMixer(nn.Module):
    """
    Single elegant mutation:
    a lightweight, detection-aware sequence mixer inserted immediately before
    the GRU decoder.

    It preserves the vertical H axis as time, uses detection occupancy and
    boundary transitions to modulate a depthwise multi-scale 1D mixer, and
    softly sharpens row tokens where connected Mongolian glyph boundaries are
    likely. This directly targets the recognition interface with minimal
    compute overhead.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.context = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False)

        self.route = nn.Conv1d(hidden * 2 + 2, 2, kernel_size=1, bias=True)
        self.token_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_gain = nn.Sequential(
            nn.Conv1d(hidden * 2 + 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_prob):
        x = seq.permute(0, 2, 1)

        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        base = self.pre(torch.cat([x, det_row, det_delta], dim=1))
        local = self.local(base)
        context = self.context(base)
        fusion = torch.cat([local, context, det_row, det_delta], dim=1)

        routes = torch.softmax(self.route(fusion), dim=1)
        mixed_hidden = routes[:, 0:1] * local + routes[:, 1:2] * context

        token_gate = self.token_gate(fusion)
        row_gain = self.row_gain(fusion)

        enriched = x + row_gain * token_gate * self.out_proj(mixed_hidden)
        return enriched.permute(0, 2, 1)


class VerticalStrokeWidthMemoryGate(nn.Module):
    """
    Single new architectural mutation:
    a lightweight sequence-conditioned width memory gate applied immediately
    before vertical strip pooling.

    For each row, it builds a content-aware width attention and a row memory
    from confident text rows, then softly rewrites the 2D feature ribbon with
    a detection-guided prototype. This targets connected, long-and-thin
    Mongolian glyph chains while preserving height as the recognition time axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.width_score = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        self.det_encoder = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(channels * 2 + hidden + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(channels + hidden + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        width_logits = self.width_score(x)
        width_attn = torch.softmax(width_logits, dim=3)
        row_tokens = (x * width_attn).sum(dim=3).permute(0, 2, 1)

        det_row = det_prob.mean(dim=3)
        det_ctx = self.det_encoder(det_row).permute(0, 2, 1)

        weights = det_row.squeeze(1).clamp_min(1e-4).unsqueeze(-1)
        memory = (row_tokens * weights).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True).clamp_min(1e-4)
        memory = memory.expand(-1, h, -1)

        similarity = F.cosine_similarity(row_tokens, memory, dim=-1, eps=1e-6).unsqueeze(-1)
        mix_in = torch.cat([row_tokens, memory, det_ctx, similarity], dim=-1).permute(0, 2, 1)
        conf_in = torch.cat([row_tokens * memory, det_ctx, similarity], dim=-1).permute(0, 2, 1)

        mix_gate = self.mix_gate(mix_in).permute(0, 2, 1).unsqueeze(-1)
        row_conf = self.row_conf(conf_in).permute(0, 2, 1).unsqueeze(-1)

        memory_map = memory.permute(0, 2, 1).unsqueeze(-1).expand(b, c, h, w)
        conf_map = row_conf.expand(b, 1, h, w)

        fused = x + conf_map * mix_gate * (memory_map - x)
        out = self.out_proj(torch.cat([fused, conf_map], dim=1))
        return self.relu(out + identity)


class VerticalAdaptiveBlankMarginGate(nn.Module):
    """
    Single architectural mutation:
    a lightweight detection-aware blank suppression gate inserted directly on the
    recognition sequence after vertical strip pooling and before the GRU.

    It models likely CTC blank regions from detection occupancy plus row-to-row
    transitions, then contracts low-evidence tokens toward a learned blank-safe
    baseline while preserving vertically ordered text rows. This is aimed at
    improving exact word decoding on connected vertical Mongolian text by
    reducing spurious activations in inter-glyph / non-text rows.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.context = nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False)

        self.blank_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.token_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 3, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.blank_proto = nn.Sequential(
            nn.Conv1d(hidden * 2 + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_prob):
        x = seq.permute(0, 2, 1)

        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        charness = (0.8 * det_row + 0.2 * (1.0 - det_delta)).clamp(0.0, 1.0)
        blankness = (1.0 - charness).clamp(0.0, 1.0)

        base = self.pre(torch.cat([x, det_row, det_delta, blankness], dim=1))
        local = self.local(base)
        context = self.context(base)
        fusion = torch.cat([local, context, det_row, det_delta, blankness], dim=1)

        blank_gate = self.blank_gate(fusion)
        token_gate = self.token_gate(fusion)
        proto = self.blank_proto(fusion)

        weights = blankness.clamp_min(1e-4)
        global_blank = (x * weights).sum(dim=2, keepdim=True) / weights.sum(dim=2, keepdim=True).clamp_min(1e-4)
        proto = 0.5 * proto + 0.5 * global_blank.expand_as(x)

        suppress = blank_gate * blankness
        refined = x + token_gate * suppress * (proto - x)
        refined = refined + charness * 0.1 * x
        refined = self.out_proj(refined)

        return refined.permute(0, 2, 1)


class VerticalSequenceCurvatureAdapter(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight row-wise sequence rectifier inserted immediately after
    vertical strip pooling and before the GRU.

    It predicts a smooth lateral re-sampling over the height-axis token
    sequence using detection occupancy and transitions. This preserves H as
    the reading-time axis while softly rectifying connected / curved vertical
    Mongolian glyph chains directly in the decoder interface.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False)
        self.context = nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False)

        self.step_head = nn.Sequential(
            nn.Conv1d(hidden * 2 + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden * 2 + 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_prob):
        x = seq.permute(0, 2, 1)
        b, c, h = x.shape

        det_row = det_prob.mean(dim=3)
        if det_row.size(-1) != h:
            det_row = F.interpolate(det_row, size=h, mode="linear", align_corners=False)

        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        base = self.pre(torch.cat([x, det_row, det_delta], dim=1))
        local = self.local(base)
        context = self.context(base)
        fusion = torch.cat([local, context, det_row, det_delta], dim=1)

        step = self.step_head(fusion).squeeze(1)
        step = step - step.mean(dim=1, keepdim=True)

        pos_shift = torch.cumsum(step, dim=1)
        pos_shift = pos_shift / pos_shift.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        max_shift = 2.0 / max(h - 1, 1)
        pos_shift = pos_shift * (1.25 * max_shift)

        base_grid = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h)
        sample_pos = (base_grid + pos_shift).clamp(-1.0, 1.0)

        x_4d = x.unsqueeze(-1)
        grid = torch.zeros(b, h, 1, 2, device=x.device, dtype=x.dtype)
        grid[..., 0] = 0.0
        grid[..., 1] = sample_pos.unsqueeze(-1)

        aligned = F.grid_sample(x_4d, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)

        mix_gate = self.mix_gate(fusion)
        row_conf = self.row_conf(fusion)

        det_conf = (0.7 * det_row + 0.3 * (1.0 - det_delta)).clamp(0.0, 1.0)
        conf = (row_conf * det_conf).clamp(0.0, 1.0)

        fused = x + conf * mix_gate * (aligned - x)
        fused = self.out_proj(fused)
        return fused.permute(0, 2, 1)


class VerticalReadingConsistencyAdapter(nn.Module):
    """
    One elegant mutation:
    a lightweight detection-aware consistency adapter inserted on the
    recognition sequence right before the GRU.

    It builds a bidirectional local consensus along the vertical reading axis,
    uses detection occupancy and transitions to estimate row reliability, and
    softly propagates neighboring evidence into unstable rows. This targets
    vertically connected Mongolian glyph chains where individual rows can be
    noisy but reading-order continuity is strong.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.local = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.context = nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False)

        self.affinity = nn.Sequential(
            nn.Conv1d(hidden * 4 + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.token_gate = nn.Sequential(
            nn.Conv1d(hidden * 4 + 2, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden * 4 + 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_prob):
        x = seq.permute(0, 2, 1)

        det_row = det_prob.mean(dim=3)
        if det_row.size(-1) != x.size(-1):
            det_row = F.interpolate(det_row, size=x.size(-1), mode="linear", align_corners=False)

        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        base = self.pre(torch.cat([x, det_row, det_delta], dim=1))
        local = self.local(base)
        context = self.context(base)

        prev_ctx = F.pad(context[:, :, :-1], (1, 0))
        next_ctx = F.pad(context[:, :, 1:], (0, 1))
        diff_prev = torch.abs(context - prev_ctx)
        diff_next = torch.abs(context - next_ctx)

        fusion = torch.cat([local, context, diff_prev, diff_next, det_row, det_delta], dim=1)

        aff = self.affinity(fusion)
        aff_prev = aff[:, 0:1]
        aff_next = aff[:, 1:2]

        prev_x = F.pad(x[:, :, :-1], (1, 0))
        next_x = F.pad(x[:, :, 1:], (0, 1))
        consensus = x + aff_prev * prev_x + aff_next * next_x
        consensus = consensus / (1.0 + aff_prev + aff_next).clamp_min(1.0)

        reliability = (0.7 * det_row + 0.3 * (1.0 - det_delta)).clamp(0.0, 1.0)
        row_conf = self.row_conf(fusion) * reliability
        token_gate = self.token_gate(fusion)

        refined = x + row_conf * token_gate * (consensus - x)
        refined = self.out_proj(refined)
        return refined.permute(0, 2, 1)


class VerticalSequenceLandmarkAttention(nn.Module):
    """
    New single architectural mutation:
    a lightweight detection-guided sequence attention block inserted on the
    recognition sequence immediately before the GRU.

    It estimates row landmarks from detection occupancy and transitions,
    builds a multi-scale vertical context over the pooled H-axis sequence,
    and uses landmark-aware gates to emphasize likely glyph-center rows while
    suppressing boundary / blank ambiguity. This preserves H as time and is
    purpose-built for connected vertical Mongolian character chains.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        self.det_encoder = nn.Sequential(
            nn.Conv1d(2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.seq_pre = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.seq_local = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.seq_long = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False)

        self.landmark_head = nn.Conv1d(hidden * 2, 2, kernel_size=1, bias=True)
        self.token_gate = nn.Sequential(
            nn.Conv1d(hidden * 3 + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_gain = nn.Sequential(
            nn.Conv1d(hidden * 3 + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_prob):
        x = seq.permute(0, 2, 1)

        det_row = det_prob.mean(dim=3)
        if det_row.size(-1) != x.size(-1):
            det_row = F.interpolate(det_row, size=x.size(-1), mode="linear", align_corners=False)

        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        det_ctx = self.det_encoder(torch.cat([det_row, det_delta], dim=1))

        seq_hidden = self.seq_pre(x)
        seq_local = self.seq_local(seq_hidden)
        seq_long = self.seq_long(seq_hidden)

        landmark_logits = self.landmark_head(torch.cat([seq_long, det_ctx], dim=1))
        landmark = torch.softmax(landmark_logits, dim=1)
        center_prior = landmark[:, 0:1]
        boundary_prior = landmark[:, 1:2]

        fusion = torch.cat([seq_local, seq_long, det_ctx, center_prior, boundary_prior], dim=1)
        token_gate = self.token_gate(fusion)
        row_gain = self.row_gain(fusion)

        support = seq_local + center_prior * (seq_long - boundary_prior * seq_local)
        refined = x + row_gain * token_gate * (support - x)
        refined = self.out_proj(refined)
        return refined.permute(0, 2, 1)


class VerticalStrokeContrastiveRouter(nn.Module):
    """
    Single elegant mutation:
    a lightweight detection-aware router that explicitly contrasts
    narrow-stroke, long-vertical, and context branches inside the recognition
    pathway before strip pooling.

    It uses detection occupancy and transitions to estimate which rows should
    favor fine local detail versus elongated vertical evidence, then softly
    rewrites features with row-wise routing while preserving H as the future
    sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        def branch(kernel_h, kernel_w):
            pad_h = kernel_h // 2
            pad_w = kernel_w // 2
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(kernel_h, kernel_w),
                    padding=(pad_h, pad_w),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        self.fine_branch = branch(3, 1)
        self.tall_branch = branch(11, 1)
        self.context_branch = branch(7, 3)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=13, padding=6, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.route_head = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_gain = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        fine = self.fine_branch(x)
        tall = self.tall_branch(x)
        context = self.context_branch(x)

        row_feat = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        row_ctx = self.row_encoder(torch.cat([row_feat, det_row, det_delta], dim=1))
        routes = torch.softmax(self.route_head(row_ctx), dim=1).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gain = self.row_gain(row_ctx).unsqueeze(-1)

        fused = (
            routes[:, 0:1] * fine +
            routes[:, 1:2] * tall +
            routes[:, 2:3] * context
        )
        enhanced = x + row_gain * ch_gate * (fused - x)

        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalRowGeometryMoE(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight row-wise mixture-of-experts rectifier for recognition features.

    It routes each height row between:
    - a narrow vertical expert for fine stroke continuity,
    - a long vertical expert for elongated ligatures,
    - a lateral support expert for width-side evidence.

    Routing is conditioned on both feature content and detection occupancy /
    transition cues, then fused back with a confidence-controlled residual.
    This preserves height as the downstream sequence axis and directly targets
    connected vertical Mongolian glyph geometry with modest compute.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 24)

        def expert(kernel_h, kernel_w):
            pad_h = kernel_h // 2
            pad_w = kernel_w // 2
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(kernel_h, kernel_w),
                    padding=(pad_h, pad_w),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        self.fine_expert = expert(3, 1)
        self.long_expert = expert(13, 1)
        self.support_expert = expert(7, 3)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.route_head = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.row_conf = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_prob):
        identity = x
        b, c, h, w = x.shape

        fine = self.fine_expert(x)
        long = self.long_expert(x)
        support = self.support_expert(x)

        row_feat = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        row_ctx = self.row_encoder(torch.cat([row_feat, det_row, det_delta], dim=1))
        routes = torch.softmax(self.route_head(row_ctx), dim=1).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_conf = self.row_conf(row_ctx).unsqueeze(-1)

        routed = (
            routes[:, 0:1] * fine +
            routes[:, 1:2] * long +
            routes[:, 2:3] * support
        )

        det_conf = (0.7 * det_row + 0.3 * (1.0 - det_delta)).unsqueeze(-1)
        conf_map = (row_conf * det_conf).expand(b, 1, h, w).clamp(0.0, 1.0)

        fused = x + conf_map * ch_gate * (routed - x)
        out = self.out_proj(torch.cat([fused, conf_map], dim=1))
        return self.relu(out + identity)


class VerticalE2ESpotter(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stn = VerticalStripSTN(in_channels=1)

        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            AsymConvBlock(32, 64),
            nn.MaxPool2d(2),
            AsymConvBlock(64, 128),
            TripletVerticalAttention(128),
            VerticalContextRefiner(128),
            VerticalGlyphConsensusGate(128),
            VerticalAnisotropicPyramidFusion(128),
            VerticalStrokePathAttention(128),
            VerticalBaselineAwareModulation(128),
            VerticalCharacterBoundaryGate(128),
            VerticalColumnMixingGate(128),
            VerticalSequenceExcitation(128),
            VerticalReadingOrderGate(128),
            VerticalCurvatureAdaptiveGate(128),
            VerticalRibbonTokenMixer(128),
            VerticalLigatureBridgeGate(128),
            VerticalRowColumnDecoupledGate(128),
            VerticalScriptPriorGate(128),
            VerticalInkDensityBalancer(128),
            VerticalInterlineContrastGate(128),
            VerticalStrokeEnergyRouter(128),
            VerticalWidthAdaptiveKernelGate(128),
            VerticalLineIntegrityGate(128),
            VerticalDynamicReadingLens(128),
            VerticalSemanticBridgeGate(128),
            VerticalDecoderFeedbackGate(128),
            VerticalLineShapeAdapter(128),
            VerticalReadingAxisMemory(128),
            nn.MaxPool2d((2, 1)),
        )
        self.det_head = nn.Conv2d(128, 1, 1)
        self.boundary_consensus_refiner = VerticalBoundaryConsensusRefiner(128)
        self.roi_proto_gate = VerticalRoIPrototypeGate(128)
        self.conf_calib_gate = VerticalConfidenceCalibrationGate(128)
        self.self_distill_gate = VerticalSelfDistilledTextGate(128)
        self.stroke_landmark_bridge = VerticalStrokeLandmarkBridge(128)
        self.columnar_deform_bridge = VerticalColumnarDeformBridge(128)
        self.stroke_continuity_bridge = VerticalStrokeContinuityBridge(128)
        self.salience_route_gate = VerticalSalienceRouteGate(128)
        self.ligature_length_modulator = VerticalLigatureLengthModulator(128)
        self.reading_guide_bridge = VerticalReadingGuideBridge(128)
        self.contrastive_ribbon_bridge = VerticalContrastiveRibbonBridge(128)
        self.row_landmark_flow = VerticalRowLandmarkFlow(128)
        self.cross_scale_roi_align_gate = VerticalCrossScaleRoIAlignGate(128)
        self.monotonic_guide_stn = VerticalMonotonicGuideSTN(128)
        self.consensus_memory_bridge = VerticalConsensusMemoryBridge(128)
        self.dual_path_row_col_ctc_gate = VerticalDualPathRowColCTCGate(128)
        self.ctc_peak_normalizer = VerticalGatedCTCPeakNormalizer(128)
        self.glyph_flow_align_bridge = VerticalGlyphFlowAlignBridge(128)
        self.script_aware_feature_denser = VerticalScriptAwareFeatureDenser(128)
        self.row_affinity_bridge = VerticalBidirectionalRowAffinityBridge(128)
        self.roiwise_script_conditioning = VerticalRoIWiseScriptConditioning(128)
        self.det_rec_coupler = VerticalDetectionRecognitionCoupler(128)
        self.blank_suppression_bridge = VerticalBlankSuppressionBridge(128)
        self.glyph_boundary_stn_bridge = VerticalGlyphBoundarySTNBridge(128)
        self.aligned_proto_mixer = VerticalAlignedPrototypeMixer(128)
        self.stroke_width_memory_gate = VerticalStrokeWidthMemoryGate(128)
        self.stroke_contrastive_router = VerticalStrokeContrastiveRouter(128)
        self.row_geometry_moe = VerticalRowGeometryMoE(128)

        self.strip_pool = HeightAwareStripPooling(128)
        self.boundary_seq_mixer = VerticalBoundaryAwareSequenceMixer(128)
        self.sequence_curvature_adapter = VerticalSequenceCurvatureAdapter(128)
        self.reading_consistency_adapter = VerticalReadingConsistencyAdapter(128)
        self.sequence_landmark_attention = VerticalSequenceLandmarkAttention(128)
        self.blank_margin_gate = VerticalAdaptiveBlankMarginGate(128)
        self.rnn = nn.GRU(128, 128, bidirectional=True, batch_first=True)
        self.attn = VerticalAttention(256)
        self.cls = nn.Linear(256, num_classes)

    def forward(self, x, boxes=None):
        x = self.stn(x)
        feats = self.backbone(x)
        det_logits = self.det_head(feats)
        det_mask = torch.sigmoid(det_logits)

        refined_feats = self.boundary_consensus_refiner(feats, det_mask)

        if boxes is None:
            return det_mask, None

        rec_feats = self.roi_proto_gate(refined_feats, det_mask)
        rec_feats = self.conf_calib_gate(rec_feats, det_mask)
        rec_feats = self.self_distill_gate(rec_feats, det_mask)
        rec_feats = self.stroke_landmark_bridge(rec_feats, det_mask)
        rec_feats = self.columnar_deform_bridge(rec_feats)
        rec_feats = self.stroke_continuity_bridge(rec_feats)
        rec_feats = self.salience_route_gate(rec_feats)
        rec_feats = self.ligature_length_modulator(rec_feats)
        rec_feats = self.reading_guide_bridge(rec_feats)
        rec_feats = self.contrastive_ribbon_bridge(rec_feats)
        rec_feats = self.row_landmark_flow(rec_feats, det_mask)
        rec_feats = self.cross_scale_roi_align_gate(rec_feats, det_mask)
        rec_feats = self.monotonic_guide_stn(rec_feats, det_mask)
        rec_feats = self.consensus_memory_bridge(rec_feats, det_mask)
        rec_feats = self.dual_path_row_col_ctc_gate(rec_feats, det_mask)
        rec_feats = self.ctc_peak_normalizer(rec_feats)
        rec_feats = self.glyph_flow_align_bridge(rec_feats, det_mask)
        rec_feats = self.script_aware_feature_denser(rec_feats, det_mask)
        rec_feats = self.row_affinity_bridge(rec_feats, det_mask)
        rec_feats = self.roiwise_script_conditioning(rec_feats, det_mask)
        rec_feats = self.det_rec_coupler(rec_feats, det_mask)
        rec_feats = self.blank_suppression_bridge(rec_feats, det_mask)
        rec_feats = self.glyph_boundary_stn_bridge(rec_feats, det_mask)
        rec_feats = self.aligned_proto_mixer(rec_feats, det_mask)
        rec_feats = self.stroke_width_memory_gate(rec_feats, det_mask)
        rec_feats = self.stroke_contrastive_router(rec_feats, det_mask)
        rec_feats = self.row_geometry_moe(rec_feats, det_mask)

        vert_feats = self.strip_pool(rec_feats)
        vert_feats = self.boundary_seq_mixer(vert_feats, det_mask)
        vert_feats = self.sequence_curvature_adapter(vert_feats, det_mask)
        vert_feats = self.reading_consistency_adapter(vert_feats, det_mask)
        vert_feats = self.sequence_landmark_attention(vert_feats, det_mask)
        vert_feats = self.blank_margin_gate(vert_feats, det_mask)

        rnn_out, _ = self.rnn(vert_feats)
        attn_out = self.attn(rnn_out)
        rec_logits = self.cls(attn_out)

        return det_mask, rec_logits


def _flatten_targets(texts_list, device):
    targets = []
    target_lengths = []
    for text in texts_list:
        if isinstance(text, torch.Tensor):
            seq = text.long().flatten().tolist()
        else:
            seq = list(text)
        seq = [int(t) for t in seq if int(t) > 0]
        if len(seq) == 0:
            seq = [1]
        targets.extend(seq)
        target_lengths.append(len(seq))
    targets = torch.tensor(targets, dtype=torch.long, device=device)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long, device=device)
    return targets, target_lengths


def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = VerticalE2ESpotter().to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Vertical E2E Model instantiated with {params / 1e6:.3f}M parameters")

    loader = make_dataloader(batch_size=2, split="train")
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    det_criterion = nn.BCELoss()
    rec_criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    print("============================================================")
    print("Starting Vertical E2E Training! Fixed budget: 300 seconds")
    print("============================================================")

    start_time = time.time()
    step = 0
    model.train()

    total_det_loss = 0.0
    total_rec_loss = 0.0
    last_det_loss = torch.tensor(0.0, device=device)
    last_rec_loss = torch.tensor(0.0, device=device)

    while time.time() - start_time < 300:
        for imgs, masks, boxes_list, texts_list in loader:
            if time.time() - start_time > 300:
                break

            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            imgs_gray = imgs.mean(dim=1, keepdim=True)
            dummy_boxes = torch.zeros(imgs.shape[0], 4, device=device)

            det_pred, rec_logits = model(imgs_gray, dummy_boxes)

            if det_pred.shape[-2:] != masks.shape[-2:]:
                masks_resized = F.interpolate(masks, size=det_pred.shape[-2:], mode="nearest")
            else:
                masks_resized = masks

            last_det_loss = det_criterion(det_pred, masks_resized)

            log_probs = F.log_softmax(rec_logits, dim=-1)
            input_lengths = torch.full(
                size=(log_probs.size(0),),
                fill_value=log_probs.size(1),
                dtype=torch.long,
                device=device,
            )
            targets, target_lengths = _flatten_targets(texts_list, device)
            last_rec_loss = rec_criterion(
                log_probs.permute(1, 0, 2),
                targets,
                input_lengths,
                target_lengths,
            )

            loss = last_det_loss + 0.5 * last_rec_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_det_loss += float(last_det_loss.item())
            total_rec_loss += float(last_rec_loss.item())
            step += 1

            if step % 10 == 0:
                elapsed = time.time() - start_time
                print(
                    f"step={step} elapsed={elapsed:.1f}s "
                    f"det_loss={last_det_loss.item():.4f} rec_loss={last_rec_loss.item():.4f}"
                )

    train_time = time.time() - start_time
    avg_det = total_det_loss / max(step, 1)
    avg_rec = total_rec_loss / max(step, 1)

    print("============================================================")
    print(f"Training finished in {train_time:.1f}s")
    print(f"avg_det_loss: {avg_det:.6f}")
    print(f"avg_rec_loss: {avg_rec:.6f}")

    model.eval()
    with torch.no_grad():
        metrics = evaluate(model)

    if isinstance(metrics, dict):
        val_bpb = metrics.get("val_bpb", None)
        for k, v in metrics.items():
            print(f"{k}: {v}")
    else:
        val_bpb = metrics
        print(f"val_bpb: {val_bpb}")

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"peak_vram_mb: {peak_vram_mb:.1f}")


if __name__ == "__main__":
    train_and_evaluate()