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


class VerticalGlyphBoundaryFlowGate(nn.Module):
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (0, 1))

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_delta], dim=1))

        step = self.step_head(row_ctx).squeeze(1)
        step = step - step.mean(dim=1, keepdim=True)

        max_shift = 2.0 / max(w - 1, 1)
        dx = torch.cumsum(step, dim=1)
        dx = dx / dx.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        dx = dx * (1.25 * max_shift)

        feat_gate = self.channel_gate(row_ctx).unsqueeze(-1)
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


class VerticalCrossScaleGatedFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 16)

        self.fine_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.coarse_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.row_gate = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=(7, 1), padding=(3, 0), bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, fine, coarse):
        fine_p = self.fine_proj(fine)
        coarse_p = self.coarse_proj(coarse)

        fine_row = fine_p.mean(dim=3)
        coarse_row = coarse_p.mean(dim=3)
        row_alpha = self.row_gate(torch.cat([fine_row, coarse_row], dim=1)).unsqueeze(-1)

        spatial_alpha = self.spatial_gate(torch.cat([fine_p, coarse_p], dim=1))
        alpha = row_alpha * spatial_alpha

        fused = fine_p + alpha * coarse_p
        return self.out(fused)


class VerticalDynamicKernelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 16)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.k3 = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False)
        self.k7 = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False)
        self.k15 = nn.Conv2d(channels, channels, kernel_size=(15, 1), padding=(7, 0), groups=channels, bias=False)

        self.row_router = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 3, kernel_size=1, bias=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        x0 = self.pre(x)

        row_ctx = x0.mean(dim=3)

        kernel_logits = self.row_router(row_ctx)
        kernel_alpha = torch.softmax(kernel_logits, dim=1).unsqueeze(2).unsqueeze(-1)

        y3 = self.k3(x0)
        y7 = self.k7(x0)
        y15 = self.k15(x0)
        mixed = kernel_alpha[:, 0] * y3 + kernel_alpha[:, 1] * y7 + kernel_alpha[:, 2] * y15

        gate = self.channel_gate(row_ctx).unsqueeze(-1)
        mixed = mixed * (1.0 + gate)

        out = self.out(mixed)
        return self.relu(out + identity)


class VerticalColumnAttentionBridge(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        assert channels % heads == 0
        head_dim = channels // heads
        self.scale = head_dim ** -0.5

        self.norm = nn.BatchNorm2d(channels)
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.det_gate = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, heads, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        x0 = self.norm(x)
        q = self.q_proj(x0).permute(0, 2, 3, 1).reshape(b * h, w, self.heads, c // self.heads).transpose(1, 2)
        k = self.k_proj(x0).permute(0, 2, 3, 1).reshape(b * h, w, self.heads, c // self.heads).transpose(1, 2)
        v = self.v_proj(x0).permute(0, 2, 3, 1).reshape(b * h, w, self.heads, c // self.heads).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        mixed = torch.matmul(attn, v)

        mixed = mixed.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        gate = self.det_gate(torch.cat([x0, det_prob], dim=1)).view(b, self.heads, h, w)
        gate = gate.permute(0, 2, 3, 1).reshape(b, h, w, self.heads, 1)
        mixed_heads = mixed.permute(0, 2, 3, 1).reshape(b, h, w, self.heads, c // self.heads)
        mixed = (mixed_heads * gate).reshape(b, h, w, c).permute(0, 3, 1, 2)

        out = self.out_proj(mixed)
        return self.relu(out + identity)


class VerticalSlantRectifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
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

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        row_ctx = self.row_encoder(torch.cat([feat_row, det_row], dim=1))

        offsets = self.offset_head(row_ctx).squeeze(1)
        offsets = offsets - offsets.mean(dim=1, keepdim=True)
        max_shift = 3.0 / max(w - 1, 1)
        offsets = offsets * max_shift

        gate = self.gate_head(row_ctx).unsqueeze(-1)
        det_gate = det_row.unsqueeze(1).unsqueeze(-1)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + offsets.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        rectified = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        fused = x + det_gate * gate * (rectified - x)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class DetectionConditionedVerticalTokenMixing(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 1, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.local_mix = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=11, padding=5, groups=channels, bias=False),
        )

        self.anchor_proj = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.mix_gate = nn.Sequential(
            nn.Conv1d(channels * 2 + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        x = seq.transpose(1, 2)
        x_in = self.pre(torch.cat([x, det_row.unsqueeze(1)], dim=1))

        local = self.local_mix(x_in)

        row_weights = torch.softmax(det_row, dim=1).unsqueeze(1)
        anchor = (x_in * row_weights).sum(dim=2, keepdim=True)
        anchor = anchor * (1.0 + self.anchor_proj(anchor))

        anchor_expanded = anchor.expand(-1, -1, h)
        gate = self.mix_gate(torch.cat([x_in, local, det_row.unsqueeze(1)], dim=1))

        mixed = x + gate * (local + anchor_expanded - x_in)
        out = self.out(mixed)
        return out.transpose(1, 2)


class VerticalDetectionGuidedSequenceRouter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 1, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.branch_k3 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )
        self.branch_k7 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )
        self.branch_dilated = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=9, padding=8, dilation=2, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

        self.router = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 3, kernel_size=1, bias=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        x = seq.transpose(1, 2)
        x_in = self.pre(torch.cat([x, det_row.unsqueeze(1)], dim=1))

        y1 = self.branch_k3(x_in)
        y2 = self.branch_k7(x_in)
        y3 = self.branch_dilated(x_in)

        router_in = torch.cat([x_in, det_row.unsqueeze(1)], dim=1)
        route = torch.softmax(self.router(router_in), dim=1).unsqueeze(2)

        mixed = route[:, 0] * y1 + route[:, 1] * y2 + route[:, 2] * y3

        gate = self.channel_gate(router_in)
        det_gate = det_row.unsqueeze(1)

        out = x + det_gate * gate * (mixed - x_in)
        out = self.out(out)
        return out.transpose(1, 2)


class VerticalGlyphContrastBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 16)

        self.row_mix = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.fg_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.bg_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        p = det_prob.clamp(1e-4, 1.0 - 1e-4)

        fg_proto = (x * p).sum(dim=3) / p.sum(dim=3).clamp_min(1e-4)
        bg_weights = 1.0 - p
        bg_proto = (x * bg_weights).sum(dim=3) / bg_weights.sum(dim=3).clamp_min(1e-4)

        det_row = p.mean(dim=3)
        contrast_strength = torch.mean(torch.abs(fg_proto - bg_proto), dim=1, keepdim=True)
        row_ctx = self.row_mix(torch.cat([fg_proto - bg_proto, det_row, contrast_strength], dim=1))

        fg_gain = self.fg_gate(row_ctx).unsqueeze(-1)
        bg_gain = self.bg_gate(row_ctx).unsqueeze(-1)
        mix = self.mix_gate(row_ctx).unsqueeze(-1)

        contrast = fg_gain * fg_proto.unsqueeze(-1) - bg_gain * bg_proto.unsqueeze(-1)
        fused = x + mix * det_row.unsqueeze(1).unsqueeze(-1) * contrast

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalScriptPrototypeAttention(nn.Module):
    def __init__(self, channels, num_prototypes=8):
        super().__init__()
        self.num_prototypes = num_prototypes
        hidden = max(channels // 2, 24)

        self.in_proj = nn.Sequential(
            nn.Conv1d(channels + 1, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.prototype_bank = nn.Parameter(torch.randn(num_prototypes, channels) * 0.02)

        self.query_proj = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.key_proj = nn.Linear(channels, channels, bias=False)
        self.value_proj = nn.Linear(channels, channels, bias=False)

        self.row_refine = nn.Sequential(
            nn.Conv1d(channels + 1, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        det_row = det_prob.mean(dim=3)
        feat_row = x.mean(dim=3)

        row_tokens = self.in_proj(torch.cat([feat_row, det_row], dim=1))
        q = self.query_proj(row_tokens).transpose(1, 2)

        proto_k = self.key_proj(self.prototype_bank).unsqueeze(0).expand(b, -1, -1)
        proto_v = self.value_proj(self.prototype_bank).unsqueeze(0).expand(b, -1, -1)

        scale = q.shape[-1] ** -0.5
        attn = torch.matmul(q, proto_k.transpose(1, 2)) * scale

        det_bias = det_row.transpose(1, 2)
        attn = attn * (0.5 + det_bias)

        assign = torch.softmax(attn, dim=-1)
        proto_ctx = torch.matmul(assign, proto_v).transpose(1, 2)

        gate = self.row_refine(torch.cat([proto_ctx, det_row], dim=1)).unsqueeze(-1)
        det_gate = det_row.unsqueeze(1).unsqueeze(-1)

        proto_map = proto_ctx.unsqueeze(-1).expand(-1, -1, -1, w)
        fused = x + gate * det_gate * (proto_map - x)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalBidirectionalRunLengthAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.local_mix = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden + 3, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.row_gain = nn.Sequential(
            nn.Conv1d(hidden + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        forward_run = torch.cumsum(det_row, dim=2)
        backward_run = torch.flip(torch.cumsum(torch.flip(det_row, dims=[2]), dim=2), dims=[2])

        forward_run = forward_run / forward_run.amax(dim=2, keepdim=True).clamp_min(1.0)
        backward_run = backward_run / backward_run.amax(dim=2, keepdim=True).clamp_min(1.0)

        row_stats = torch.cat([det_row, forward_run, backward_run], dim=1)
        row_ctx = self.local_mix(torch.cat([feat_row, row_stats], dim=1))
        gate_in = torch.cat([row_ctx, row_stats], dim=1)

        ch_gate = self.channel_gate(gate_in).unsqueeze(-1)
        row_gain = self.row_gain(gate_in).unsqueeze(-1)

        continuity = (0.5 * (forward_run + backward_run) * (1.0 - det_delta)).unsqueeze(1).unsqueeze(-1)
        continuity = continuity.clamp(0.0, 1.0)

        row_prior = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        fused = x + row_gain * continuity * ch_gate * (row_prior - x)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalInkPriorAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.ink_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        energy = torch.mean(torch.abs(x), dim=1, keepdim=True).mean(dim=3)
        vgrad = torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1]), dim=1, keepdim=True).mean(dim=3)
        vgrad = F.pad(vgrad, (1, 0))
        det_row = det_prob.mean(dim=3)

        row_ctx = self.row_encoder(torch.cat([feat_row, energy, vgrad, det_row], dim=1))

        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        ink_gate = self.ink_gate(row_ctx).unsqueeze(-1)

        ink_prior = (0.45 * det_row + 0.35 * energy + 0.20 * vgrad).clamp(0.0, 1.0).unsqueeze(1).unsqueeze(-1)
        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)

        fused = x + ink_gate * ink_prior * ch_gate * (row_proto - x)
        out = self.out_proj(torch.cat([fused, ink_prior.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalGlyphEnergyBridge(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.energy_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)

        energy = x.abs().mean(dim=1, keepdim=True).mean(dim=3)
        vgrad = torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1]), dim=1, keepdim=True).mean(dim=3)
        vgrad = F.pad(vgrad, (1, 0))

        width_focus = det_prob.amax(dim=3) - det_prob.mean(dim=3)
        width_focus = width_focus.clamp(0.0, 1.0)

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, energy, vgrad, width_focus], dim=1))
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        energy_gate = self.energy_gate(row_ctx).unsqueeze(-1)

        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        glyph_energy = (0.40 * det_row + 0.25 * energy + 0.20 * vgrad + 0.15 * width_focus).clamp(0.0, 1.0)
        glyph_energy_map = glyph_energy.unsqueeze(1).unsqueeze(-1)

        fused = x + energy_gate * glyph_energy_map * ch_gate * (row_proto - x)
        out = self.out_proj(torch.cat([fused, glyph_energy_map.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalBoundaryAwareTripletAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 16)

        self.hc_branch = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.Sigmoid(),
        )
        self.wc_branch = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.Sigmoid(),
        )
        self.hw_branch = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=(7, 7), padding=3, bias=True),
            nn.Sigmoid(),
        )

        self.boundary_gate = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def _pool_compress(self, x):
        max_map = torch.max(x, dim=1, keepdim=True)[0]
        avg_map = torch.mean(x, dim=1, keepdim=True)
        return torch.cat([max_map, avg_map], dim=1)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        x_hc = x.permute(0, 3, 1, 2).reshape(b * w, c, h, 1)
        a_hc = self.hc_branch(self._pool_compress(x_hc))
        a_hc = a_hc.reshape(b, w, h, 1).permute(0, 3, 2, 1)

        x_wc = x.permute(0, 2, 1, 3).reshape(b * h, c, w, 1)
        a_wc = self.wc_branch(self._pool_compress(x_wc))
        a_wc = a_wc.reshape(b, h, w, 1).permute(0, 3, 1, 2)

        a_hw = self.hw_branch(self._pool_compress(x))

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        feat_row = x.mean(dim=3)

        row_gate = self.boundary_gate(torch.cat([feat_row, det_row, det_delta], dim=1)).unsqueeze(-1)
        boundary_strength = (0.5 * det_row + 0.5 * det_delta).clamp(0.0, 1.0).unsqueeze(1).unsqueeze(-1)

        attn = (a_hc + a_wc + a_hw) / 3.0
        enhanced = x * (1.0 + attn)
        fused = x + row_gate * boundary_strength * (enhanced - x)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalWidthPrototypeRouter(nn.Module):
    def __init__(self, channels, num_prototypes=4):
        super().__init__()
        self.num_prototypes = num_prototypes
        hidden = max(channels // 2, 16)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.query_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.proto_logits = nn.Conv2d(channels, num_prototypes, kernel_size=1, bias=True)

        self.row_refine = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        x0 = self.pre(x)

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        q = self.query_proj(x0).permute(0, 2, 3, 1)

        assign_logits = self.proto_logits(x0) + 1.5 * (det_prob - 0.5)
        assign = torch.softmax(assign_logits, dim=1)

        proto_weights = assign * (0.25 + 0.75 * det_prob)
        denom = proto_weights.sum(dim=3, keepdim=True).clamp_min(1e-4)
        prototypes = torch.einsum("bphw,bchw->bphc", proto_weights, x0) / denom.squeeze(-1).unsqueeze(-1)

        attn = torch.einsum("bhwc,bphc->bhwp", q, prototypes) * (c ** -0.5)
        attn = torch.softmax(attn, dim=-1)

        mixed = torch.einsum("bhwp,bphc->bhwc", attn, prototypes).permute(0, 3, 1, 2)

        det_row = det_prob.mean(dim=3)
        assign_entropy = -(assign.clamp_min(1e-6) * torch.log(assign.clamp_min(1e-6))).sum(dim=1)
        max_entropy = torch.log(torch.tensor(float(self.num_prototypes), device=x.device, dtype=x.dtype)).clamp_min(1e-6)
        assign_conf = 1.0 - assign_entropy / max_entropy
        row_conf = assign_conf.mean(dim=2, keepdim=False).unsqueeze(1)

        feat_row = x0.mean(dim=3)
        row_ctx = self.row_refine(torch.cat([feat_row, det_row, row_conf], dim=1))
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gain = self.row_gain(row_ctx).unsqueeze(-1)

        fused = x + row_gain * det_row.unsqueeze(1).unsqueeze(-1) * ch_gate * (mixed - x0)
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalLineDescriptorSTN(nn.Module):
    """
    Elegant single mutation:
    a lightweight detection-conditioned horizontal STN that predicts a small
    per-row x-offset field and rectifies slanted/curved vertical text before
    strip pooling. Height remains the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.channel_gate = nn.Sequential(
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        energy = x.abs().mean(dim=1).mean(dim=2, keepdim=False).unsqueeze(1)

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, det_delta, energy], dim=1))

        raw_offsets = self.offset_head(row_ctx).squeeze(1)
        raw_offsets = raw_offsets - raw_offsets.mean(dim=1, keepdim=True)

        smooth_offsets = F.avg_pool1d(raw_offsets.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        max_shift = 4.0 / max(w - 1, 1)
        offsets = smooth_offsets * max_shift

        feat_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_conf = self.conf_head(row_ctx).unsqueeze(-1)

        warp_strength = (0.55 * det_row + 0.30 * det_peak + 0.15 * (1.0 - det_delta)).clamp(0.0, 1.0)
        warp_strength = (warp_strength.unsqueeze(1).unsqueeze(-1) * row_conf).clamp(0.0, 1.0)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + offsets.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        rectified = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        fused = x + warp_strength * ((rectified * (1.0 + feat_gate)) - x)

        out = self.out_proj(torch.cat([fused, warp_strength.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalBoundaryConsensusRefiner(nn.Module):
    """
    Single architectural mutation:
    a lightweight detector-recognizer bridge that predicts a vertical boundary
    consensus map from both detection and recognition features, then sharpens
    line interiors while preserving top-bottom character transition boundaries.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels * 2 + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.boundary_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, rec_feat, det_logits):
        identity = rec_feat
        b, c, h, w = rec_feat.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = rec_feat.mean(dim=3)
        feat_delta = torch.mean(torch.abs(rec_feat[:, :, 1:] - rec_feat[:, :, :-1]), dim=3)
        feat_delta = F.pad(feat_delta, (1, 0))

        det_row = det_prob.mean(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        det_peak = det_prob.amax(dim=3)

        row_ctx = self.row_encoder(torch.cat([feat_row, feat_delta, det_row, det_delta, det_peak], dim=1))

        boundary = self.boundary_head(row_ctx)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        mix = self.mix_gate(row_ctx).unsqueeze(-1)

        interior = (1.0 - boundary).clamp(0.0, 1.0)
        consensus = (0.55 * interior + 0.30 * det_row + 0.15 * det_peak).clamp(0.0, 1.0)
        consensus_map = consensus.unsqueeze(1).unsqueeze(-1).expand(b, 1, h, w)

        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        sharpened = rec_feat + ch_gate * consensus_map * (row_proto - rec_feat)

        out = self.out_proj(torch.cat([mix * sharpened + (1.0 - mix) * rec_feat, consensus_map], dim=1))
        return self.relu(out + identity)


class VerticalTransitionAwareCTCRefiner(nn.Module):
    """
    Elegant mutation:
    a lightweight post-strip sequence refiner that explicitly models top-bottom
    transition boundaries from both sequence dynamics and detector priors.
    It sharpens character transition zones for CTC without changing the height
    axis convention.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 3, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=11, padding=5, groups=channels, bias=False),
        )

        self.boundary_encoder = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.transition_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.blank_suppress = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        x = seq.transpose(1, 2)

        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2, keepdim=False)
        seq_delta = F.pad(seq_delta, (1, 0)).unsqueeze(1)

        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        x_in = self.pre(torch.cat([x, det_row.unsqueeze(1), det_delta, seq_delta], dim=1))
        local_ctx = self.context(x_in)

        boundary_ctx = self.boundary_encoder(torch.cat([local_ctx, det_row.unsqueeze(1), det_delta, seq_delta], dim=1))
        transition = self.transition_gate(boundary_ctx)
        ch_gate = self.channel_gate(boundary_ctx)
        suppress = self.blank_suppress(boundary_ctx)

        row_weights = torch.softmax((det_row + det_delta + seq_delta.squeeze(1)).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * row_weights).sum(dim=2, keepdim=True).expand(-1, -1, h)

        refined = x + transition * ch_gate * (local_ctx + 0.5 * anchor - x_in)
        refined = refined * (1.0 + 0.1 * suppress * transition)

        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalDetectionAwareStripTokenRefiner(nn.Module):
    """
    Single new architectural mutation:
    refines the vertically pooled strip tokens before sequence decoding by
    re-injecting width-distribution evidence from detection. This preserves the
    height axis as sequence time while helping distinguish connected glyph runs
    from background/noise via per-row width moments.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=13, padding=6, groups=channels, bias=False),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.transition_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_mass = det_prob.sum(dim=3)
        width_norm = float(det_prob.shape[-1]) if det_prob.shape[-1] > 0 else 1.0
        det_mass = det_mass / width_norm

        grid_x = torch.linspace(-1.0, 1.0, det_prob.shape[-1], device=det_prob.device, dtype=det_prob.dtype).view(1, 1, -1)
        det_center = (det_prob.squeeze(1) * grid_x).sum(dim=2) / det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_var = ((grid_x - det_center.unsqueeze(-1)) ** 2 * det_prob.squeeze(1)).sum(dim=2) / det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_peak = F.interpolate(det_peak.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_mass = F.interpolate(det_mass.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_var = F.interpolate(det_var.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_mass, det_var], dim=1)
        x_in = self.pre(torch.cat([x, stats], dim=1))
        local = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([local, stats], dim=1))
        ch_gate = self.channel_gate(row_ctx)
        mix = self.mix_gate(row_ctx)
        transition = self.transition_gate(row_ctx)

        importance = (0.40 * det_row + 0.25 * det_peak + 0.20 * det_mass + 0.15 * (1.0 - det_var)).clamp(0.0, 1.0)
        transition_prior = (0.6 * seq_delta + 0.4 * F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))).clamp(0.0, 1.0)

        anchor_w = torch.softmax((importance + transition_prior).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        refined = x + mix * ch_gate * (local + 0.35 * anchor - x_in)
        refined = refined * (1.0 + 0.1 * transition * transition_prior.unsqueeze(1))

        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalBoundaryAlignedStripPooling(nn.Module):
    """
    New architectural mutation:
    detection-guided width alignment before vertical strip pooling.
    For each row, estimate the lateral text center and softly re-center features
    horizontally, then fuse center-aligned and original pooled descriptors.
    This preserves height as the sequence axis while reducing width drift from
    slanted/curved/noisy vertical archive lines.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.shift_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.conf_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.width_attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 2 + 3, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
        )

    def _pool(self, feats):
        max_strip = feats.amax(dim=3)
        attn = torch.softmax(self.width_attn(feats), dim=3)
        avg_strip = (feats * attn).sum(dim=3)
        return 0.5 * (max_strip + avg_strip)

    def forward(self, feats, det_logits):
        b, c, h, w = feats.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = feats.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=feats.device, dtype=feats.dtype).view(1, 1, w)
        det_mass = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / det_mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * det_prob.squeeze(1)).sum(dim=2) / det_mass
        det_focus = (1.0 - det_var).clamp(0.0, 1.0).unsqueeze(1)

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, det_center.unsqueeze(1), det_focus], dim=1))

        learned_shift = self.shift_head(row_ctx).squeeze(1)
        learned_shift = learned_shift - learned_shift.mean(dim=1, keepdim=True)

        center_prior = -det_center
        shift = 0.75 * center_prior + 0.25 * learned_shift
        shift = F.avg_pool1d(shift.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        max_shift = 4.0 / max(w - 1, 1)
        shift = shift.clamp(-1.0, 1.0) * max_shift

        conf = self.conf_head(row_ctx).squeeze(1)
        align_strength = (0.55 * det_row.squeeze(1) + 0.30 * det_peak.squeeze(1) + 0.15 * det_focus.squeeze(1)) * conf
        align_strength = align_strength.clamp(0.0, 1.0)

        yy = torch.linspace(-1.0, 1.0, h, device=feats.device, dtype=feats.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=feats.device, dtype=feats.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + shift.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        aligned = F.grid_sample(feats, grid, mode="bilinear", padding_mode="border", align_corners=True)
        strength_map = align_strength.unsqueeze(1).unsqueeze(-1)
        mixed_feats = feats + strength_map * (aligned - feats)

        pooled_orig = self._pool(feats)
        pooled_aligned = self._pool(mixed_feats)

        fused = self.fuse(
            torch.cat(
                [
                    pooled_orig,
                    pooled_aligned,
                    det_row,
                    det_peak,
                    align_strength.unsqueeze(1),
                ],
                dim=1,
            )
        )
        return fused.permute(0, 2, 1)


class VerticalReadingOrderMemory(nn.Module):
    """
    Single architectural mutation:
    a lightweight detector-guided vertical memory cell inserted right before the
    GRU. It builds a directional top-to-bottom / bottom-to-top recurrent prior
    over strip tokens using only cheap 1D recurrences, encouraging stable
    reading-order continuity for connected vertical Mongolian glyph chains.
    Height remains the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.in_proj = nn.Sequential(
            nn.Conv1d(channels + 3, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.forward_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.backward_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.update_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.mix_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def _scan(self, x, gate, reverse=False):
        if reverse:
            x = torch.flip(x, dims=[2])
            gate = torch.flip(gate, dims=[2])

        b, c, h = x.shape
        state = torch.zeros(b, c, device=x.device, dtype=x.dtype)
        outs = []
        for i in range(h):
            xi = x[:, :, i]
            gi = gate[:, :, i]
            state = gi * state + (1.0 - gi) * xi
            outs.append(state.unsqueeze(2))
        out = torch.cat(outs, dim=2)

        if reverse:
            out = torch.flip(out, dims=[2])
        return out

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        det_delta = torch.abs(det_row[:, 1:] - det_row[:, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        det_smooth = F.avg_pool1d(det_row.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_delta, det_smooth], dim=1)

        x_in = self.in_proj(torch.cat([x, stats], dim=1))
        f_gate = self.forward_gate(torch.cat([x_in, stats], dim=1))
        b_gate = self.backward_gate(torch.cat([x_in, stats], dim=1))

        f_mem = self._scan(x_in, f_gate, reverse=False)
        b_mem = self._scan(x_in, b_gate, reverse=True)

        update = self.update_gate(torch.cat([0.5 * (f_mem + b_mem), stats], dim=1))
        mix = self.mix_gate(torch.cat([x_in, stats], dim=1))

        refined = x + mix * (0.5 * (f_mem + b_mem) + 0.2 * update - x_in)
        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalGlyphTransitionMemory(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned top-bottom transition memory inserted on
    recognition feature maps before strip pooling. It builds forward/backward
    row memories over width-compressed features, then writes them back with
    transition-aware gating to stabilize connected vertical glyph boundaries
    without changing the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 3, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.f_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.b_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.write_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.transition_gate = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def _scan(self, x, gate, reverse=False):
        if reverse:
            x = torch.flip(x, dims=[2])
            gate = torch.flip(gate, dims=[2])

        b, c, h = x.shape
        state = torch.zeros(b, c, device=x.device, dtype=x.dtype)
        outs = []
        for i in range(h):
            xi = x[:, :, i]
            gi = gate[:, :, i]
            state = gi * state + (1.0 - gi) * xi
            outs.append(state.unsqueeze(2))
        out = torch.cat(outs, dim=2)

        if reverse:
            out = torch.flip(out, dims=[2])
        return out

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        feat_delta = torch.mean(torch.abs(feat_row[:, :, 1:] - feat_row[:, :, :-1]), dim=1, keepdim=True)
        feat_delta = F.pad(feat_delta, (1, 0))

        stats = torch.cat([det_row, det_peak, 0.5 * (det_delta + feat_delta)], dim=1)

        row_tokens = self.pre(torch.cat([feat_row, stats], dim=1))
        f_mem = self._scan(row_tokens, self.f_gate(torch.cat([row_tokens, stats], dim=1)), reverse=False)
        b_mem = self._scan(row_tokens, self.b_gate(torch.cat([row_tokens, stats], dim=1)), reverse=True)

        mem = 0.5 * (f_mem + b_mem)
        write = self.write_gate(torch.cat([mem, stats], dim=1)).unsqueeze(-1)
        transition = self.transition_gate(torch.cat([mem, stats], dim=1)).unsqueeze(-1)

        transition_prior = (0.45 * det_row + 0.30 * det_peak + 0.25 * (1.0 - det_delta)).clamp(0.0, 1.0)
        transition_map = (transition * transition_prior.unsqueeze(1).unsqueeze(-1)).clamp(0.0, 1.0)

        mem_map = mem.unsqueeze(-1).expand(-1, -1, -1, w)
        fused = x + write * transition_map * (mem_map - x)

        out = self.out_proj(torch.cat([fused, transition_map.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalGlyphStrokeCoherenceGate(nn.Module):
    """
    Single elegant mutation:
    a lightweight detector-conditioned stroke coherence gate inserted on the
    recognition feature map before strip pooling. It estimates per-row vertical
    stroke continuity and transition saliency from feature gradients plus
    detection priors, then selectively reinforces coherent glyph interiors while
    preserving top-bottom character boundaries.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.coherence_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.boundary_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        vgrad = torch.mean(torch.abs(x[:, :, 1:] - x[:, :, :-1]), dim=(1, 3), keepdim=False).unsqueeze(1)
        vgrad = F.pad(vgrad, (1, 0))

        row_energy = x.abs().mean(dim=(1, 3), keepdim=False).unsqueeze(1)

        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, vgrad, row_energy, det_delta], dim=1))

        coherence = self.coherence_head(row_ctx)
        boundary = self.boundary_head(row_ctx)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        smooth_coherence = F.avg_pool1d(coherence, kernel_size=5, stride=1, padding=2)
        stroke_conf = (0.40 * det_row + 0.25 * det_peak + 0.20 * row_energy + 0.15 * (1.0 - vgrad)).clamp(0.0, 1.0)
        write_strength = (smooth_coherence * (1.0 - boundary) * stroke_conf).clamp(0.0, 1.0)

        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        local_smooth = F.avg_pool2d(x, kernel_size=(3, 1), stride=1, padding=(1, 0))
        target = 0.7 * row_proto + 0.3 * local_smooth

        strength_map = write_strength.unsqueeze(-1)
        fused = x + ch_gate * strength_map * (target - x)

        out = self.out_proj(torch.cat([fused, strength_map.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalInterGlyphSeparator(nn.Module):
    """
    Single elegant mutation:
    a lightweight detector-conditioned separator inserted just before strip
    pooling. It predicts top-bottom transition likelihoods and uses them to
    suppress feature bleeding across adjacent connected glyphs while preserving
    coherent interiors, which is especially helpful for vertical Mongolian CTC.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.sep_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.interior_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        feat_delta = torch.mean(torch.abs(feat_row[:, :, 1:] - feat_row[:, :, :-1]), dim=1, keepdim=True)
        feat_delta = F.pad(feat_delta, (1, 0))
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, feat_delta, det_delta], dim=1))

        sep = self.sep_head(row_ctx)
        sep = F.avg_pool1d(sep, kernel_size=3, stride=1, padding=1)
        interior = self.interior_head(row_ctx)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        prev_row = F.pad(feat_row[:, :, :-1], (1, 0))
        next_row = F.pad(feat_row[:, :, 1:], (0, 1))
        neighbor_proto = 0.5 * (prev_row + next_row)

        separator_strength = (0.45 * sep + 0.30 * det_delta + 0.25 * feat_delta).clamp(0.0, 1.0)
        interior_strength = (0.55 * interior + 0.30 * det_row + 0.15 * det_peak).clamp(0.0, 1.0)

        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        neighbor_map = neighbor_proto.unsqueeze(-1).expand(-1, -1, -1, w)

        target = interior_strength.unsqueeze(-1) * row_proto - 0.35 * separator_strength.unsqueeze(-1) * neighbor_map
        write = (interior_strength * (1.0 - 0.5 * separator_strength)).clamp(0.0, 1.0).unsqueeze(-1)

        fused = x + ch_gate * write * (target - x)
        sep_map = separator_strength.unsqueeze(-1).expand(-1, 1, h, w)

        out = self.out_proj(torch.cat([fused, sep_map], dim=1))
        return self.relu(out + identity)


class VerticalDetectorRecognitionCoupler(nn.Module):
    """
    Single elegant mutation:
    a lightweight bidirectional bridge that lets recognition features sharpen
    detector evidence, then feeds the sharpened detector back into recognition.
    It specifically emphasizes top-bottom text continuity and boundary cues for
    vertical Mongolian without changing the height-as-time convention.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.det_delta_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.rec_channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.rec_mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, rec_feat, det_logits):
        identity = rec_feat
        b, c, h, w = rec_feat.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = rec_feat.mean(dim=3)
        feat_energy = rec_feat.abs().mean(dim=1, keepdim=True).mean(dim=3)
        feat_delta = torch.mean(torch.abs(rec_feat[:, :, 1:] - rec_feat[:, :, :-1]), dim=(1, 3), keepdim=False).unsqueeze(1)
        feat_delta = F.pad(feat_delta, (1, 0))

        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, feat_delta, det_delta], dim=1))

        det_delta_refine = self.det_delta_head(row_ctx)
        refined_det_row = (det_row + 0.15 * det_delta_refine + 0.10 * feat_energy).clamp(0.0, 1.0)

        refined_det_map = refined_det_row.unsqueeze(-1).expand(-1, -1, -1, w)
        rec_gate = self.rec_channel_gate(row_ctx).unsqueeze(-1)
        mix = self.rec_mix_gate(row_ctx).unsqueeze(-1)

        row_proto = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)
        det_boundary = torch.abs(refined_det_row[:, :, 1:] - refined_det_row[:, :, :-1])
        det_boundary = F.pad(det_boundary, (1, 0))
        support = (0.60 * refined_det_row + 0.25 * det_peak + 0.15 * (1.0 - det_boundary)).clamp(0.0, 1.0)
        support_map = support.unsqueeze(1).unsqueeze(-1)

        fused = rec_feat + mix * rec_gate * support_map * (row_proto - rec_feat)
        out = self.out_proj(torch.cat([fused, refined_det_map], dim=1))
        return self.relu(out + identity)


class VerticalDetectionGuidedBlankSuppression(nn.Module):
    """
    Single elegant mutation:
    a lightweight detector-conditioned pre-CTC logit refiner that suppresses
    blank dominance on rows with strong text evidence while preserving blanks on
    weak/noisy rows. This targets connected vertical Mongolian glyph runs where
    CTC often over-emits blanks between adjacent characters.
    """
    def __init__(self, channels, num_classes):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=11, padding=5, groups=channels, bias=False),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.feature_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.blank_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.char_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.delta_proj = nn.Linear(channels, num_classes + 1)

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))
        det_smooth = F.avg_pool1d(det_row, kernel_size=5, stride=1, padding=2)

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_peak = F.interpolate(det_peak.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_delta = F.interpolate(det_delta.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_smooth = F.interpolate(det_smooth.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_delta, det_smooth], dim=1)

        x_in = self.pre(torch.cat([x, stats], dim=1))
        ctx = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([ctx, stats], dim=1))
        feat_gate = self.feature_gate(row_ctx).transpose(1, 2)

        support = (0.45 * det_row + 0.30 * det_peak + 0.15 * det_smooth + 0.10 * (1.0 - det_delta)).clamp(0.0, 1.0)
        boundary = (0.6 * det_delta + 0.4 * torch.abs(det_row - det_smooth)).clamp(0.0, 1.0)

        refined_seq = seq + feat_gate * (ctx.transpose(1, 2) - seq)

        delta_logits = self.delta_proj(refined_seq)
        blank_gate = self.blank_gate(row_ctx).transpose(1, 2)
        char_gate = self.char_gate(row_ctx).transpose(1, 2)

        blank_bias = blank_gate * support.unsqueeze(-1)
        char_bias = char_gate * (0.7 * support + 0.3 * boundary).unsqueeze(-1)

        delta_logits = delta_logits.clone()
        delta_logits[..., 0:1] = delta_logits[..., 0:1] - 1.5 * blank_bias
        if delta_logits.shape[-1] > 1:
            delta_logits[..., 1:] = delta_logits[..., 1:] + 0.5 * char_bias

        return delta_logits


class VerticalCharacterBoundaryAdapter(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned boundary adapter inserted after the GRU.
    It explicitly estimates top-bottom character transition zones from sequence
    dynamics plus detector priors, then sharpens non-boundary interiors and
    preserves transition rows before final CTC logits. Height remains time.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 48)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=13, padding=6, groups=channels, bias=False),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.interior_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.boundary_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_peak = F.interpolate(det_peak.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_delta = F.interpolate(det_delta.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))
        seq_energy = torch.mean(torch.abs(seq), dim=2)

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_delta, seq_delta], dim=1)

        x_in = self.pre(torch.cat([x, stats], dim=1))
        ctx = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([ctx, stats], dim=1))
        interior = self.interior_gate(row_ctx)
        boundary = self.boundary_gate(row_ctx)
        ch_gate = self.channel_gate(row_ctx)
        mix = self.mix_gate(row_ctx)

        interior_prior = (0.45 * det_row + 0.25 * det_peak + 0.20 * (1.0 - det_delta) + 0.10 * seq_energy).clamp(0.0, 1.0)
        boundary_prior = (0.55 * seq_delta + 0.45 * det_delta).clamp(0.0, 1.0)

        prev_x = F.pad(x[:, :, :-1], (1, 0))
        next_x = F.pad(x[:, :, 1:], (0, 1))
        neighbor = 0.5 * (prev_x + next_x)

        anchor_w = torch.softmax((interior_prior + 0.5 * boundary_prior).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        interior_strength = (interior * interior_prior.unsqueeze(1)).clamp(0.0, 1.0)
        boundary_strength = (boundary * boundary_prior.unsqueeze(1)).clamp(0.0, 1.0)

        target = ctx + 0.30 * anchor - 0.20 * boundary_strength * neighbor
        refined = x + mix * ch_gate * interior_strength * (target - x_in)
        refined = refined * (1.0 + 0.05 * (interior_strength - boundary_strength))

        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalDetectorRecognizerLoopRefinement(nn.Module):
    """
    Single elegant architectural mutation:
    after initial recognition logits are produced, feed their confidence and
    boundary structure back into detection and sequence features. This creates a
    lightweight detector-recognizer feedback loop specialized for connected
    vertical Mongolian text without changing height-as-time.
    """
    def __init__(self, seq_channels, num_classes):
        super().__init__()
        hidden = max(seq_channels // 2, 32)

        self.det_row_encoder = nn.Sequential(
            nn.Conv1d(seq_channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.det_delta_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.det_conf_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.seq_encoder = nn.Sequential(
            nn.Conv1d(seq_channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.seq_gate = nn.Sequential(
            nn.Conv1d(hidden, seq_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.seq_mix = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.blank = 0
        self.num_classes = num_classes

    def forward(self, det_logits, seq, rec_logits):
        b, h, _ = seq.shape
        _, _, hd, wd = det_logits.shape

        rec_prob = torch.softmax(rec_logits, dim=-1)
        blank_prob = rec_prob[..., self.blank]
        char_prob = 1.0 - blank_prob
        top2 = torch.topk(rec_prob, k=min(2, rec_prob.shape[-1]), dim=-1).values
        margin = top2[..., 0] - (top2[..., 1] if top2.shape[-1] > 1 else 0.0)
        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3).squeeze(1)
        if det_row.shape[-1] != h:
            det_row_h = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
        else:
            det_row_h = det_row

        char_delta = torch.abs(char_prob[:, 1:] - char_prob[:, :-1])
        char_delta = F.pad(char_delta, (1, 0))
        det_delta_h = torch.abs(det_row_h[:, 1:] - det_row_h[:, :-1])
        det_delta_h = F.pad(det_delta_h, (1, 0))

        x = seq.transpose(1, 2)

        det_row_ctx = self.det_row_encoder(
            torch.cat(
                [
                    x,
                    char_prob.unsqueeze(1),
                    margin.unsqueeze(1),
                    char_delta.unsqueeze(1),
                    seq_delta.unsqueeze(1),
                    det_row_h.unsqueeze(1),
                ],
                dim=1,
            )
        )
        det_delta = self.det_delta_head(det_row_ctx).squeeze(1)
        det_conf = self.det_conf_head(det_row_ctx).squeeze(1)

        refined_det_row_h = (
            det_row_h
            + 0.20 * det_conf * det_delta
            + 0.10 * det_conf * (char_prob - blank_prob).clamp(-1.0, 1.0)
        ).clamp(0.0, 1.0)

        refined_det_row = refined_det_row_h
        if refined_det_row.shape[-1] != hd:
            refined_det_row = F.interpolate(refined_det_row.unsqueeze(1), size=hd, mode="linear", align_corners=False).squeeze(1)

        refined_det_map = refined_det_row.unsqueeze(1).unsqueeze(-1).expand(b, 1, hd, wd)
        det_logits_refined = det_logits + 2.0 * (refined_det_map - det_prob)

        seq_ctx = self.seq_encoder(
            torch.cat(
                [
                    x,
                    refined_det_row_h.unsqueeze(1),
                    char_prob.unsqueeze(1),
                    margin.unsqueeze(1),
                    char_delta.unsqueeze(1),
                ],
                dim=1,
            )
        )
        seq_gate = self.seq_gate(seq_ctx)
        seq_mix = self.seq_mix(seq_ctx)

        support = (0.40 * refined_det_row_h + 0.30 * char_prob + 0.20 * margin + 0.10 * (1.0 - char_delta)).clamp(0.0, 1.0)
        anchor_w = torch.softmax((support + 0.5 * seq_delta).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        refined_seq = x + seq_mix * seq_gate * ((seq_ctx + 0.25 * anchor) - x)
        refined_seq = refined_seq * (1.0 + 0.05 * support.unsqueeze(1))

        return det_logits_refined, refined_seq.transpose(1, 2)


class VerticalBaselineAdaptiveStripAttention(nn.Module):
    """
    Single elegant mutation:
    a lightweight detector-conditioned baseline-adaptive strip attention placed
    immediately after strip pooling. It models top-bottom writing baseline drift
    and connected-glyph continuity using only 1D row operations, then softly
    re-centers and sharpens sequence tokens while preserving height as time.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 5, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=9, padding=4, groups=channels, bias=False),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.offset_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.anchor_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.conf_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        width = det_prob.shape[-1]
        x_coords = torch.linspace(-1.0, 1.0, width, device=det_prob.device, dtype=det_prob.dtype).view(1, 1, width)
        det_mass = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / det_mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * det_prob.squeeze(1)).sum(dim=2) / det_mass
        det_focus = (1.0 - det_var).clamp(0.0, 1.0)

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_peak = F.interpolate(det_peak.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_center = F.interpolate(det_center.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_focus = F.interpolate(det_focus.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        det_delta = torch.abs(det_row[:, 1:] - det_row[:, :-1])
        det_delta = F.pad(det_delta, (1, 0))

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_center, det_focus, det_delta], dim=1)

        x_in = self.pre(torch.cat([x, stats], dim=1))
        local = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([local, stats], dim=1))
        offset = self.offset_head(row_ctx).squeeze(1)
        offset = offset - offset.mean(dim=1, keepdim=True)

        conf = self.conf_head(row_ctx).squeeze(1)
        mix_gate = self.mix_gate(row_ctx)
        anchor_gate = self.anchor_gate(row_ctx)

        shifted = x_in + 0.25 * offset.unsqueeze(1) * (F.pad(x_in[:, :, :-1], (1, 0)) - F.pad(x_in[:, :, 1:], (0, 1)))
        shifted = 0.5 * shifted + 0.5 * local

        importance = (0.35 * det_row + 0.25 * det_peak + 0.20 * det_focus + 0.20 * (1.0 - det_delta)).clamp(0.0, 1.0)
        anchor_w = torch.softmax((importance + 0.2 * (1.0 - det_center.abs())).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        support = (importance * conf).unsqueeze(1)
        refined = x + support * mix_gate * (shifted - x_in) + 0.25 * support * anchor_gate * (anchor - x_in)

        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalWidthMomentCalibrator(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned calibrator inserted immediately after the
    detection-guided strip pooling. It uses per-row width moments of detector
    evidence (center, spread, mass, sharpness) to softly rescale strip tokens,
    helping the recognizer distinguish compact glyph cores from noisy wide
    background responses while preserving height as the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 6, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=9, padding=4, groups=channels, bias=False),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 6, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.bias_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        width = det_prob.shape[-1]

        x_coords = torch.linspace(-1.0, 1.0, width, device=det_prob.device, dtype=det_prob.dtype).view(1, 1, width)
        p = det_prob.squeeze(1)
        mass = p.sum(dim=2).clamp_min(1e-4)
        center = (p * x_coords).sum(dim=2) / mass
        var = ((x_coords - center.unsqueeze(-1)) ** 2 * p).sum(dim=2) / mass
        spread = torch.sqrt(var.clamp_min(1e-6))
        sharpness = (det_peak - det_row).clamp(0.0, 1.0)
        delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))

        if det_row.shape[-1] != h:
            def resize_stat(t):
                return F.interpolate(t.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

            det_row = resize_stat(det_row)
            det_peak = resize_stat(det_peak)
            center = resize_stat(center)
            spread = resize_stat(spread)
            sharpness = resize_stat(sharpness)
            delta = resize_stat(delta)
            mass = resize_stat((mass / max(float(width), 1.0)).clamp(0.0, 1.0))
        else:
            mass = (mass / max(float(width), 1.0)).clamp(0.0, 1.0)

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, mass, center, spread, sharpness], dim=1)

        x_in = self.pre(torch.cat([x, stats], dim=1))
        local = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([local, stats], dim=1))
        ch_gate = self.channel_gate(row_ctx)
        mix = self.mix_gate(row_ctx)
        bias = self.bias_gate(row_ctx)

        compactness = (1.0 - spread).clamp(0.0, 1.0)
        support = (0.30 * det_row + 0.20 * det_peak + 0.20 * mass + 0.20 * compactness + 0.10 * sharpness).clamp(0.0, 1.0)
        stability = (1.0 - 0.5 * delta - 0.25 * center.abs()).clamp(0.0, 1.0)

        anchor_w = torch.softmax((support + 0.5 * stability).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        refined = x + mix * ch_gate * (local + 0.30 * anchor - x_in)
        refined = refined + 0.10 * bias * (support * stability).unsqueeze(1)
        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalDetectorConditionedRoPEMixing(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned sequence mixer inserted after the GRU.
    It applies rotary positional mixing over the vertical token sequence, then
    uses detector priors to gate how much long-range top-bottom context should
    refine each row. Height remains the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 48)
        self.channels = channels
        self.mix_channels = channels if channels % 2 == 0 else channels - 1

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.q_proj = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def _apply_rope(self, x):
        b, c, h = x.shape
        mix_c = self.mix_channels
        if mix_c <= 0:
            return x

        x_main = x[:, :mix_c, :]
        x_rest = x[:, mix_c:, :]

        half = mix_c // 2
        pos = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h)
        freq = torch.arange(half, device=x.device, dtype=x.dtype).view(1, half, 1)
        inv_freq = 1.0 / (10000.0 ** (freq / max(float(half), 1.0)))
        theta = pos * inv_freq * (2.0 * torch.pi)

        cos = torch.cos(theta)
        sin = torch.sin(theta)

        x1 = x_main[:, 0::2, :]
        x2 = x_main[:, 1::2, :]

        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos

        y = torch.stack([y1, y2], dim=2).flatten(1, 2)
        if x_rest.numel() > 0:
            y = torch.cat([y, x_rest], dim=1)
        return y

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        det_smooth = F.avg_pool1d(det_row.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        if det_row.shape[-1] != h:
            def resize_stat(t):
                return F.interpolate(t.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

            det_row = resize_stat(det_row)
            det_peak = resize_stat(det_peak)
            det_delta = resize_stat(det_delta)
            det_smooth = resize_stat(det_smooth)

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_delta, det_smooth], dim=1)

        x_in = self.pre(torch.cat([x, stats], dim=1))
        q = self._apply_rope(self.q_proj(x_in))
        k = self._apply_rope(self.k_proj(x_in))
        v = self.v_proj(x_in)

        scale = c ** -0.5
        attn = torch.matmul(q.transpose(1, 2), k) * scale
        support = (0.45 * det_row + 0.25 * det_peak + 0.15 * det_smooth + 0.15 * (1.0 - det_delta)).clamp(0.0, 1.0)
        attn = attn + 0.75 * support.unsqueeze(1)
        attn = torch.softmax(attn, dim=-1)

        mixed = torch.matmul(attn, v.transpose(1, 2)).transpose(1, 2)

        row_ctx = self.row_encoder(torch.cat([mixed, stats], dim=1))
        ch_gate = self.channel_gate(row_ctx)
        mix_gate = self.mix_gate(row_ctx)

        refined = x + mix_gate * ch_gate * (mixed - x_in)
        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalWidthStabilizedDeformableStripPooling(nn.Module):
    """
    Single elegant mutation:
    replace the previous strip pooling with a lightweight detector-conditioned
    width-deformable strip pooling. For each vertical row, it predicts a small
    center shift and span adjustment, samples three lateral support points
    (left/center/right) around the inferred text core, and fuses them with the
    original width attention pooling. This preserves height as the sequence axis
    while making pooling more robust to long thin strokes, width drift, and
    locally connected glyph structure in vertical Mongolian text.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.shift_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.span_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.conf_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.width_attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 4 + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
        )

    def _attn_pool(self, feats):
        max_strip = feats.amax(dim=3)
        attn = torch.softmax(self.width_attn(feats), dim=3)
        avg_strip = (feats * attn).sum(dim=3)
        return 0.5 * (max_strip + avg_strip)

    def _sample_columns(self, feats, centers, offsets):
        b, c, h, w = feats.shape
        y = torch.linspace(-1.0, 1.0, h, device=feats.device, dtype=feats.dtype).view(1, h, 1, 1).expand(b, h, 1, 1)
        x = (centers + offsets).clamp(-1.0, 1.0).unsqueeze(-1).unsqueeze(-1)
        grid = torch.cat([x, y], dim=-1)
        sampled = F.grid_sample(feats, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.squeeze(-1)

    def forward(self, feats, det_logits):
        b, c, h, w = feats.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = feats.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=feats.device, dtype=feats.dtype).view(1, 1, w)
        p = det_prob.squeeze(1)
        mass = p.sum(dim=2).clamp_min(1e-4)
        det_center = (p * x_coords).sum(dim=2) / mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * p).sum(dim=2) / mass
        det_spread = torch.sqrt(det_var.clamp_min(1e-6))
        det_focus = (1.0 - det_var).clamp(0.0, 1.0)

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    feat_row,
                    det_row,
                    det_peak,
                    det_center.unsqueeze(1),
                    det_spread.unsqueeze(1),
                    det_focus.unsqueeze(1),
                ],
                dim=1,
            )
        )

        learned_shift = self.shift_head(row_ctx).squeeze(1)
        learned_shift = learned_shift - learned_shift.mean(dim=1, keepdim=True)
        learned_shift = F.avg_pool1d(learned_shift.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        span = self.span_head(row_ctx).squeeze(1)
        conf = self.conf_head(row_ctx).squeeze(1)

        center = (0.75 * det_center + 0.25 * learned_shift).clamp(-1.0, 1.0)
        base_halfspan = (0.35 * det_spread + 0.10).clamp(0.06, 0.55)
        halfspan = (base_halfspan * (0.6 + 0.8 * span)).clamp(0.05, 0.65)

        left = self._sample_columns(feats, center, -halfspan)
        mid = self._sample_columns(feats, center, torch.zeros_like(halfspan))
        right = self._sample_columns(feats, center, halfspan)

        pooled_orig = self._attn_pool(feats)

        support = (0.45 * det_row.squeeze(1) + 0.25 * det_peak.squeeze(1) + 0.20 * det_focus + 0.10 * (1.0 - det_spread)).clamp(0.0, 1.0)
        support = (support * conf).clamp(0.0, 1.0).unsqueeze(1)

        fused = self.fuse(
            torch.cat(
                [
                    pooled_orig,
                    left,
                    mid,
                    right,
                    det_row,
                    det_peak,
                    support,
                    halfspan.unsqueeze(1),
                ],
                dim=1,
            )
        )
        return fused.permute(0, 2, 1)


class VerticalCenterlineContrastiveRefiner(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned centerline contrastive refiner inserted on
    recognition feature maps before strip pooling. For each vertical row it
    estimates a text centerline and a narrow stroke core vs flank background
    profile, then writes back a contrast-enhanced prototype. This targets long,
    thin, connected Mongolian strokes while preserving height as the sequence
    axis and keeping compute modest.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 6, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.shift_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.width_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def _sample_columns(self, feats, x_pos):
        b, c, h, w = feats.shape
        yy = torch.linspace(-1.0, 1.0, h, device=feats.device, dtype=feats.dtype).view(1, h, 1, 1).expand(b, h, 1, 1)
        xx = x_pos.clamp(-1.0, 1.0).unsqueeze(-1).unsqueeze(-1)
        grid = torch.cat([xx, yy], dim=-1)
        sampled = F.grid_sample(feats, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.squeeze(-1)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        p = det_prob.squeeze(1)
        mass = p.sum(dim=2).clamp_min(1e-4)
        det_center = (p * x_coords).sum(dim=2) / mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * p).sum(dim=2) / mass
        det_spread = torch.sqrt(det_var.clamp_min(1e-6))
        det_focus = (1.0 - det_var).clamp(0.0, 1.0)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    feat_row,
                    det_row,
                    det_peak,
                    det_center.unsqueeze(1),
                    det_spread.unsqueeze(1),
                    det_focus.unsqueeze(1),
                    det_delta,
                ],
                dim=1,
            )
        )

        learned_shift = self.shift_head(row_ctx).squeeze(1)
        learned_shift = learned_shift - learned_shift.mean(dim=1, keepdim=True)
        learned_shift = F.avg_pool1d(learned_shift.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        center = (0.80 * det_center + 0.20 * learned_shift).clamp(-1.0, 1.0)

        base_span = (0.30 * det_spread + 0.08).clamp(0.05, 0.45)
        width_gain = self.width_head(row_ctx).squeeze(1)
        core_span = (base_span * (0.55 + 0.65 * width_gain)).clamp(0.04, 0.35)
        flank_span = (core_span * 1.9 + 0.04).clamp(0.08, 0.70)

        core = self._sample_columns(x, center)
        left = self._sample_columns(x, center - flank_span)
        right = self._sample_columns(x, center + flank_span)
        flank = 0.5 * (left + right)

        contrast = core - flank
        row_proto = feat_row
        enhanced_row = row_proto + 0.75 * contrast

        support = (0.40 * det_row.squeeze(1) + 0.25 * det_peak.squeeze(1) + 0.20 * det_focus + 0.15 * (1.0 - det_delta.squeeze(1))).clamp(0.0, 1.0)
        support_map = (support.unsqueeze(1).unsqueeze(-1) * self.mix_gate(row_ctx).unsqueeze(-1)).clamp(0.0, 1.0)

        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        target = enhanced_row.unsqueeze(-1).expand(-1, -1, -1, w)

        fused = x + ch_gate * support_map * (target - x)
        out = self.out_proj(torch.cat([fused, support_map.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalRowPairRelationAdapter(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned pairwise row relation adapter inserted
    after the GRU. It builds transition-aware local affinities between adjacent
    top-bottom tokens and fuses previous/current/next evidence with detector
    priors, helping connected vertical Mongolian glyphs maintain interior
    continuity while preserving sharp row-to-row character boundaries.
    Height remains the sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 48)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 5, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.prev_pair = nn.Sequential(
            nn.Conv1d(channels * 2 + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )
        self.next_pair = nn.Sequential(
            nn.Conv1d(channels * 2 + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.prev_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.next_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.transition_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix_gate = nn.Sequential(
            nn.Conv1d(hidden * 2 + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        det_smooth = F.avg_pool1d(det_row.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        if det_row.shape[-1] != h:
            def resize_stat(t):
                return F.interpolate(t.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

            det_row = resize_stat(det_row)
            det_peak = resize_stat(det_peak)
            det_delta = resize_stat(det_delta)
            det_smooth = resize_stat(det_smooth)

        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))

        x = seq.transpose(1, 2)
        stats = torch.stack([det_row, det_peak, det_delta, det_smooth, seq_delta], dim=1)
        x_in = self.pre(torch.cat([x, stats], dim=1))

        prev_x = F.pad(x_in[:, :, :-1], (1, 0))
        next_x = F.pad(x_in[:, :, 1:], (0, 1))
        prev_delta = torch.mean(torch.abs(x_in - prev_x), dim=1, keepdim=True)
        next_delta = torch.mean(torch.abs(x_in - next_x), dim=1, keepdim=True)

        prev_ctx = self.prev_pair(torch.cat([x_in, prev_x, stats, prev_delta], dim=1))
        next_ctx = self.next_pair(torch.cat([x_in, next_x, stats, next_delta], dim=1))

        prev_msg = self.prev_gate(prev_ctx) * (prev_x - x_in)
        next_msg = self.next_gate(next_ctx) * (next_x - x_in)

        global_ctx = torch.cat([prev_ctx, next_ctx, stats], dim=1)
        transition = self.transition_gate(global_ctx)
        mix = self.mix_gate(global_ctx)

        continuity = (0.45 * det_row + 0.20 * det_peak + 0.20 * det_smooth + 0.15 * (1.0 - det_delta)).clamp(0.0, 1.0)
        boundary = (0.55 * det_delta + 0.45 * seq_delta).clamp(0.0, 1.0)

        pair_mix = (1.0 - transition) * prev_msg + transition * next_msg
        support = (continuity * (1.0 - 0.5 * boundary)).clamp(0.0, 1.0).unsqueeze(1)

        refined = x + support * mix * pair_mix
        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalStrokeTopologyAggregator(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned topology aggregator inserted on the
    recognition feature map before strip pooling. It estimates a narrow vertical
    stroke centerline and learns how much to combine a thin core response, a
    wider contextual response, and the original row descriptor. This encourages
    long connected Mongolian strokes to stay coherent while preserving
    top-bottom transitions.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.core_conv = nn.Conv2d(channels, channels, kernel_size=(9, 1), padding=(4, 0), groups=channels, bias=False)
        self.context_conv = nn.Conv2d(channels, channels, kernel_size=(21, 1), padding=(10, 0), groups=channels, bias=False)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 6, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.shift_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )
        self.core_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.context_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.write_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def _sample_column(self, feats, x_pos):
        b, c, h, w = feats.shape
        yy = torch.linspace(-1.0, 1.0, h, device=feats.device, dtype=feats.dtype).view(1, h, 1, 1).expand(b, h, 1, 1)
        xx = x_pos.clamp(-1.0, 1.0).unsqueeze(-1).unsqueeze(-1)
        grid = torch.cat([xx, yy], dim=-1)
        sampled = F.grid_sample(feats, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.squeeze(-1)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        x0 = self.pre(x)

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        p = det_prob.squeeze(1)
        mass = p.sum(dim=2).clamp_min(1e-4)
        det_center = (p * x_coords).sum(dim=2) / mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * p).sum(dim=2) / mass
        det_spread = torch.sqrt(det_var.clamp_min(1e-6))
        det_focus = (1.0 - det_var).clamp(0.0, 1.0)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))

        feat_row = x0.mean(dim=3)
        core_map = self.core_conv(x0)
        context_map = self.context_conv(x0)
        core_row = core_map.mean(dim=3)
        context_row = context_map.mean(dim=3)

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    feat_row,
                    det_row,
                    det_peak,
                    det_center.unsqueeze(1),
                    det_spread.unsqueeze(1),
                    det_focus.unsqueeze(1),
                    det_delta,
                ],
                dim=1,
            )
        )

        learned_shift = self.shift_head(row_ctx).squeeze(1)
        learned_shift = learned_shift - learned_shift.mean(dim=1, keepdim=True)
        learned_shift = F.avg_pool1d(learned_shift.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        center = (0.85 * det_center + 0.15 * learned_shift).clamp(-1.0, 1.0)
        centerline = self._sample_column(x0, center)

        core_gate = self.core_gate(row_ctx).unsqueeze(-1)
        context_gate = self.context_gate(row_ctx).unsqueeze(-1)
        write = self.write_gate(row_ctx).unsqueeze(-1)

        support = (0.40 * det_row + 0.25 * det_peak + 0.20 * det_focus.unsqueeze(1) + 0.15 * (1.0 - det_delta)).clamp(0.0, 1.0)
        support_map = support.unsqueeze(1).unsqueeze(-1)

        topo_row = 0.45 * centerline + 0.30 * core_row + 0.25 * context_row
        row_target = core_gate * topo_row.unsqueeze(-1) + context_gate * feat_row.unsqueeze(-1)
        row_target = row_target.squeeze(-1)
        target_map = row_target.unsqueeze(-1).expand(-1, -1, -1, w)

        fused = x + write * support_map * (target_map - x0)
        out = self.out_proj(torch.cat([fused, support_map.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalRowCurvatureAdapter(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned curvature adapter inserted on the
    recognition feature map just before strip pooling. It estimates per-row
    centerline drift and local slope/curvature from detector width moments,
    then performs a gentle horizontal warp with a row-aware confidence gate.
    This specifically targets subtly curved/slanted vertical Mongolian lines
    while preserving height as the sequence axis and keeping compute modest.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 6, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.shift_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.curvature_head = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Tanh(),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        p = det_prob.squeeze(1)
        mass = p.sum(dim=2).clamp_min(1e-4)
        det_center = (p * x_coords).sum(dim=2) / mass
        det_var = ((x_coords - det_center.unsqueeze(-1)) ** 2 * p).sum(dim=2) / mass
        det_focus = (1.0 - det_var).clamp(0.0, 1.0)

        center_slope = F.pad(det_center[:, 1:] - det_center[:, :-1], (1, 0))
        center_curve = F.pad(center_slope[:, 1:] - center_slope[:, :-1], (1, 0))

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    feat_row,
                    det_row,
                    det_peak,
                    det_center.unsqueeze(1),
                    det_focus.unsqueeze(1),
                    center_slope.unsqueeze(1),
                    center_curve.unsqueeze(1),
                ],
                dim=1,
            )
        )

        shift = self.shift_head(row_ctx).squeeze(1)
        shift = shift - shift.mean(dim=1, keepdim=True)
        shift = F.avg_pool1d(shift.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        curve = self.curvature_head(row_ctx).squeeze(1)
        curve = F.avg_pool1d(curve.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)

        center_prior = -0.65 * det_center - 0.25 * center_slope - 0.10 * center_curve
        learned = 0.70 * center_prior + 0.20 * shift + 0.10 * curve

        max_shift = 3.0 / max(w - 1, 1)
        offsets = learned.clamp(-1.0, 1.0) * max_shift

        conf = self.conf_head(row_ctx).unsqueeze(-1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        warp_strength = (0.45 * det_row + 0.25 * det_peak + 0.20 * det_focus.unsqueeze(1) + 0.10 * (1.0 - center_slope.abs().unsqueeze(1))).clamp(0.0, 1.0)
        warp_strength = (warp_strength.unsqueeze(-1) * conf).clamp(0.0, 1.0)

        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + offsets.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        fused = x + warp_strength * ((warped * (1.0 + ch_gate)) - x)

        out = self.out_proj(torch.cat([fused, warp_strength.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class VerticalRowAffinityRectifier(nn.Module):
    """
    Single elegant architectural mutation:
    a lightweight detector-conditioned row-affinity rectifier inserted on the
    recognition feature map immediately before strip pooling. It estimates, for
    each vertical row, how strongly it should borrow information from the
    previous and next rows based on detector continuity and feature similarity.
    This sharpens connected vertical Mongolian glyph interiors while preserving
    top-bottom character transition boundaries, without changing height as the
    sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv1d(channels + 4, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.pair_encoder = nn.Sequential(
            nn.Conv1d(channels * 3 + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.prev_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.next_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.write_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.transition_head = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        feat_row = x.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))

        prev_row = F.pad(feat_row[:, :, :-1], (1, 0))
        next_row = F.pad(feat_row[:, :, 1:], (0, 1))
        prev_diff = torch.mean(torch.abs(feat_row - prev_row), dim=1, keepdim=True)
        next_diff = torch.mean(torch.abs(feat_row - next_row), dim=1, keepdim=True)
        feat_delta = 0.5 * (prev_diff + next_diff)

        x_in = self.pre(torch.cat([feat_row, det_row, det_peak, det_delta, feat_delta], dim=1))
        row_ctx = self.pair_encoder(torch.cat([x_in, prev_row, next_row, det_row, det_peak, det_delta, feat_delta], dim=1))

        prev_gate = self.prev_gate(row_ctx).unsqueeze(-1)
        next_gate = self.next_gate(row_ctx).unsqueeze(-1)
        write = self.write_gate(row_ctx).unsqueeze(-1)
        transition = self.transition_head(row_ctx)

        continuity = (0.45 * det_row + 0.25 * det_peak + 0.20 * (1.0 - det_delta) + 0.10 * (1.0 - feat_delta)).clamp(0.0, 1.0)
        boundary = (0.60 * det_delta + 0.40 * feat_delta).clamp(0.0, 1.0)
        smooth_write = (write * continuity.unsqueeze(1).unsqueeze(-1) * (1.0 - 0.65 * boundary.unsqueeze(1).unsqueeze(-1))).clamp(0.0, 1.0)

        prev_map = prev_row.unsqueeze(-1).expand(-1, -1, -1, w)
        next_map = next_row.unsqueeze(-1).expand(-1, -1, -1, w)
        center_map = feat_row.unsqueeze(-1).expand(-1, -1, -1, w)

        neighbor = (1.0 - transition.unsqueeze(1).unsqueeze(-1)) * prev_gate * prev_map + transition.unsqueeze(1).unsqueeze(-1) * next_gate * next_map
        target = 0.65 * center_map + 0.35 * neighbor

        fused = x + smooth_write * (target - x)
        out = self.out_proj(torch.cat([fused, smooth_write.expand(-1, 1, h, w)], dim=1))
        return self.relu(out + identity)


class SimpleFPNTextDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        c1, c2, c3 = 32, 64, 128

        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            AsymConvBlock(c1, c1),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            AsymConvBlock(c1, c2),
            AsymConvBlock(c2, c2),
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            AsymConvBlock(c2, c3),
            AsymConvBlock(c3, c3),
        )

        self.lat2 = nn.Conv2d(c2, 64, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(c3, 64, kernel_size=1, bias=False)
        self.out3 = AsymConvBlock(64, 64)
        self.cross_scale_fuse = VerticalCrossScaleGatedFusion(64)
        self.out2 = AsymConvBlock(64, 64)

        self.det_head = nn.Sequential(
            AsymConvBlock(64, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        self.rec_refine = nn.Sequential(
            AsymConvBlock(64, 64),
            AsymConvBlock(64, 64),
        )
        self.dynamic_vertical_context = VerticalDynamicKernelAttention(64)
        self.boundary_flow_gate = VerticalGlyphBoundaryFlowGate(64)
        self.slant_rectifier = VerticalSlantRectifier(64)
        self.column_attention_bridge = VerticalColumnAttentionBridge(64, heads=4)
        self.glyph_contrast_bridge = VerticalGlyphContrastBridge(64)
        self.prototype_attention = VerticalScriptPrototypeAttention(64, num_prototypes=8)
        self.run_length_attention = VerticalBidirectionalRunLengthAttention(64)
        self.ink_prior_attention = VerticalInkPriorAttention(64)
        self.glyph_energy_bridge = VerticalGlyphEnergyBridge(64)
        self.boundary_triplet_attention = VerticalBoundaryAwareTripletAttention(64)
        self.width_prototype_router = VerticalWidthPrototypeRouter(64, num_prototypes=4)
        self.line_descriptor_stn = VerticalLineDescriptorSTN(64)
        self.boundary_consensus_refiner = VerticalBoundaryConsensusRefiner(64)
        self.glyph_transition_memory = VerticalGlyphTransitionMemory(64)
        self.stroke_coherence_gate = VerticalGlyphStrokeCoherenceGate(64)
        self.inter_glyph_separator = VerticalInterGlyphSeparator(64)
        self.det_rec_coupler = VerticalDetectorRecognitionCoupler(64)
        self.centerline_contrastive_refiner = VerticalCenterlineContrastiveRefiner(64)
        self.stroke_topology_aggregator = VerticalStrokeTopologyAggregator(64)
        self.row_curvature_adapter = VerticalRowCurvatureAdapter(64)
        self.row_affinity_rectifier = VerticalRowAffinityRectifier(64)
        self.strip_pool = VerticalWidthStabilizedDeformableStripPooling(64)
        self.width_moment_calibrator = VerticalWidthMomentCalibrator(64)
        self.baseline_adaptive_strip_attention = VerticalBaselineAdaptiveStripAttention(64)
        self.strip_token_refiner = VerticalDetectionAwareStripTokenRefiner(64)
        self.token_mixer = DetectionConditionedVerticalTokenMixing(64)
        self.sequence_router = VerticalDetectionGuidedSequenceRouter(64)
        self.transition_aware_ctc_refiner = VerticalTransitionAwareCTCRefiner(64)
        self.reading_order_memory = VerticalReadingOrderMemory(64)

        self.seq_proj = nn.Linear(64, 96)
        self.gru = nn.GRU(
            input_size=96,
            hidden_size=96,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.char_boundary_adapter = VerticalCharacterBoundaryAdapter(192)
        self.row_pair_relation_adapter = VerticalRowPairRelationAdapter(192)
        self.det_conditioned_rope_mixing = VerticalDetectorConditionedRoPEMixing(192)
        self.char_head = nn.Linear(192, num_classes + 1)
        self.det_rec_loop_refine = VerticalDetectorRecognizerLoopRefinement(192, num_classes)
        self.blank_suppression = VerticalDetectionGuidedBlankSuppression(192, num_classes)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)

        p3 = self.out3(self.lat3(c3))
        p3_up = F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        p2 = self.cross_scale_fuse(self.lat2(c2), p3_up)
        p2 = self.out2(p2)

        det_logits = F.interpolate(self.det_head(p2), size=x.shape[-2:], mode="bilinear", align_corners=False)

        rec_feat = self.rec_refine(p2)
        rec_feat = self.dynamic_vertical_context(rec_feat)
        rec_feat = self.boundary_flow_gate(rec_feat, det_logits)
        rec_feat = self.slant_rectifier(rec_feat, det_logits)
        rec_feat = self.column_attention_bridge(rec_feat, det_logits)
        rec_feat = self.glyph_contrast_bridge(rec_feat, det_logits)
        rec_feat = self.prototype_attention(rec_feat, det_logits)
        rec_feat = self.run_length_attention(rec_feat, det_logits)
        rec_feat = self.ink_prior_attention(rec_feat, det_logits)
        rec_feat = self.glyph_energy_bridge(rec_feat, det_logits)
        rec_feat = self.boundary_triplet_attention(rec_feat, det_logits)
        rec_feat = self.width_prototype_router(rec_feat, det_logits)
        rec_feat = self.line_descriptor_stn(rec_feat, det_logits)
        rec_feat = self.boundary_consensus_refiner(rec_feat, det_logits)
        rec_feat = self.glyph_transition_memory(rec_feat, det_logits)
        rec_feat = self.stroke_coherence_gate(rec_feat, det_logits)
        rec_feat = self.inter_glyph_separator(rec_feat, det_logits)
        rec_feat = self.det_rec_coupler(rec_feat, det_logits)
        rec_feat = self.centerline_contrastive_refiner(rec_feat, det_logits)
        rec_feat = self.stroke_topology_aggregator(rec_feat, det_logits)
        rec_feat = self.row_curvature_adapter(rec_feat, det_logits)
        rec_feat = self.row_affinity_rectifier(rec_feat, det_logits)
        seq = self.strip_pool(rec_feat, det_logits)
        seq = self.width_moment_calibrator(seq, det_logits)
        seq = self.baseline_adaptive_strip_attention(seq, det_logits)
        seq = self.strip_token_refiner(seq, det_logits)
        seq = self.token_mixer(seq, det_logits)
        seq = self.sequence_router(seq, det_logits)
        seq = self.transition_aware_ctc_refiner(seq, det_logits)
        seq = self.reading_order_memory(seq, det_logits)
        seq = self.seq_proj(seq)
        seq, _ = self.gru(seq)
        seq = self.char_boundary_adapter(seq, det_logits)
        seq = self.row_pair_relation_adapter(seq, det_logits)
        seq = self.det_conditioned_rope_mixing(seq, det_logits)

        rec_logits = self.char_head(seq)
        det_logits, seq = self.det_rec_loop_refine(det_logits, seq, rec_logits)
        rec_logits = self.char_head(seq)
        rec_logits = rec_logits + self.blank_suppression(seq, det_logits)

        return det_logits, rec_logits


def ctc_targets_from_labels(labels):
    targets = []
    lengths = []
    for seq in labels:
        seq = seq[seq > 0]
        targets.append(seq)
        lengths.append(seq.numel())
    if len(targets) == 0:
        return torch.zeros(0, dtype=torch.long, device=labels.device), torch.zeros(0, dtype=torch.long, device=labels.device)
    return torch.cat(targets, dim=0), torch.tensor(lengths, dtype=torch.long, device=labels.device)


def detection_loss_fn(logits, targets):
    pos = targets.sum().clamp_min(1.0)
    neg = (1.0 - targets).sum().clamp_min(1.0)
    pos_weight = (neg / pos).clamp(1.0, 8.0)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

    prob = torch.sigmoid(logits)
    pt = prob * targets + (1.0 - prob) * (1.0 - targets)
    focal = ((1.0 - pt) ** 2 * F.binary_cross_entropy_with_logits(logits, targets, reduction="none")).mean()
    return 0.5 * bce + 0.5 * focal


def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = make_dataloader(split="train")
    val_loader = make_dataloader(split="val")

    model = SimpleFPNTextDetector(NUM_CLASSES).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    start = time.time()
    peak_vram_mb = 0.0

    while time.time() - start < 300:
        model.train()
        for batch in train_loader:
            if time.time() - start >= 300:
                break

            images = batch["image"].to(device)
            det_targets = batch["heatmap"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)

            det_logits, rec_logits = model(images)

            det_loss = detection_loss_fn(det_logits, det_targets)

            log_probs = F.log_softmax(rec_logits, dim=-1).permute(1, 0, 2)
            input_lengths = torch.full(
                size=(images.size(0),),
                fill_value=log_probs.size(0),
                dtype=torch.long,
                device=device,
            )
            targets, target_lengths = ctc_targets_from_labels(labels)
            rec_loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

            loss = det_loss + rec_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            if device == "cuda":
                peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024 * 1024))

    metrics = evaluate(model, val_loader, device=device)
    print(f"val_bpb: {metrics['val_bpb']:.6f}")
    print(f"peak_vram_mb: {peak_vram_mb:.1f}")


if __name__ == "__main__":
    train_model()