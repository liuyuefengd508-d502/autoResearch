import math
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


class VerticalLineDescriptorSTN(nn.Module):
    """
    Lightweight detection-conditioned horizontal STN that predicts a small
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
        energy = x.abs().mean(dim=1).mean(dim=2, keepdim=False).unsqueeze(1).expand(-1, 1, h)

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


class VerticalBoundaryAlignedStripPooling(nn.Module):
    """
    Architectural mutation:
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
        mass = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / mass
        det_var = (((x_coords - det_center.unsqueeze(-1)) ** 2) * det_prob.squeeze(1)).sum(dim=2) / mass
        det_focus = (1.0 - det_var.clamp(0.0, 1.0)).clamp(0.0, 1.0)

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, det_center.unsqueeze(1), det_focus.unsqueeze(1)], dim=1))
        raw_shift = self.shift_head(row_ctx).squeeze(1)
        conf = self.conf_head(row_ctx).squeeze(1)

        target_shift = -det_center
        shift = (0.65 * target_shift + 0.35 * raw_shift) * conf * (0.5 + 0.5 * det_focus)
        max_shift = 4.0 / max(w - 1, 1)
        shift = shift.clamp(-max_shift, max_shift)

        yy = torch.linspace(-1.0, 1.0, h, device=feats.device, dtype=feats.dtype).view(1, h, 1).expand(b, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=feats.device, dtype=feats.dtype).view(1, 1, w).expand(b, h, w)
        grid_x = (xx + shift.unsqueeze(-1)).clamp(-1.0, 1.0)
        grid = torch.stack([grid_x, yy], dim=-1)

        aligned = F.grid_sample(feats, grid, mode="bilinear", padding_mode="border", align_corners=True)

        pooled_orig = self._pool(feats)
        pooled_aligned = self._pool(aligned)

        meta = torch.stack([det_row.squeeze(1), det_peak.squeeze(1), det_focus], dim=1)
        fused = self.fuse(torch.cat([pooled_orig, pooled_aligned, meta], dim=1))
        return fused.permute(0, 2, 1)


class VerticalDetectionAwareStripTokenRefiner(nn.Module):
    """
    Refines the vertically pooled strip tokens before sequence decoding by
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
        numer = (det_prob.squeeze(1) * grid_x).sum(dim=2)
        denom = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = numer / denom
        det_var = (((grid_x - det_center.unsqueeze(-1)) ** 2) * det_prob.squeeze(1)).sum(dim=2) / denom

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row, size=h, mode="linear", align_corners=False)
            det_peak = F.interpolate(det_peak, size=h, mode="linear", align_corners=False)
            det_mass = F.interpolate(det_mass, size=h, mode="linear", align_corners=False)
            det_var = F.interpolate(det_var.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))

        x = seq.transpose(1, 2)
        stats = torch.cat([det_row, det_peak, det_mass, det_var.unsqueeze(1)], dim=1)
        x_in = self.pre(torch.cat([x, stats], dim=1))
        local = self.context(x_in)

        row_ctx = self.row_encoder(torch.cat([local, stats], dim=1))
        ch_gate = self.channel_gate(row_ctx)
        mix = self.mix_gate(row_ctx)
        transition = self.transition_gate(row_ctx)

        det_row_1d = det_row.squeeze(1)
        det_peak_1d = det_peak.squeeze(1)
        det_mass_1d = det_mass.squeeze(1)

        importance = (0.40 * det_row_1d + 0.25 * det_peak_1d + 0.20 * det_mass_1d + 0.15 * (1.0 - det_var)).clamp(0.0, 1.0)
        transition_prior = (0.6 * seq_delta + 0.4 * F.pad(torch.abs(det_row_1d[:, 1:] - det_row_1d[:, :-1]), (1, 0))).clamp(0.0, 1.0)

        anchor_w = torch.softmax((importance + transition_prior).clamp_min(0.0), dim=1).unsqueeze(1)
        anchor = (x_in * anchor_w).sum(dim=2, keepdim=True).expand(-1, -1, h)

        refined = x + mix * ch_gate * (local + 0.35 * anchor - x_in)
        refined = refined * (1.0 + 0.1 * transition * transition_prior.unsqueeze(1))

        out = self.out(refined)
        return out.transpose(1, 2)


class VerticalTripletAttention(nn.Module):
    """
    Lightweight triplet-style attention tailored for vertical Mongolian text.
    It models channel-height and width-height interactions while preserving
    the height axis for downstream sequence decoding.
    """
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2

        self.hc_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(kernel_size, 1), padding=(padding, 0), bias=False),
            nn.Sigmoid(),
        )
        self.hw_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(kernel_size, 1), padding=(padding, 0), bias=False),
            nn.Sigmoid(),
        )
        self.cw_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(kernel_size, 1), padding=(padding, 0), bias=False),
            nn.Sigmoid(),
        )

        self.mix = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def _z_pool(self, x):
        return torch.cat([x.max(dim=1, keepdim=True)[0], x.mean(dim=1, keepdim=True)], dim=1)

    def forward(self, x):
        x_perm_hc = x.permute(0, 2, 1, 3).contiguous()
        attn_hc = self.hc_gate(self._z_pool(x_perm_hc))
        out_hc = (x_perm_hc * attn_hc).permute(0, 2, 1, 3).contiguous()

        x_perm_hw = x
        attn_hw = self.hw_gate(self._z_pool(x_perm_hw))
        out_hw = x_perm_hw * attn_hw

        x_perm_cw = x.permute(0, 3, 1, 2).contiguous()
        attn_cw = self.cw_gate(self._z_pool(x_perm_cw))
        out_cw = (x_perm_cw * attn_cw).permute(0, 2, 3, 1).contiguous()

        merged = torch.cat([out_hc, out_hw, out_cw], dim=1)
        gate = self.mix(merged)
        fused = (out_hc + out_hw + out_cw) / 3.0
        return x + gate * (fused - x)


class VerticalMorphologicalContext(nn.Module):
    """
    Elegant architectural mutation:
    detection-aware multi-kernel vertical morphology injected into the shared
    FPN feature map. It combines long-thin asymmetric receptive fields with a
    soft top-down row gating signal derived from the current detection logits.
    This strengthens connected vertical character strokes while suppressing
    background clutter before both detection refinement and recognition.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.branch_v7 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.branch_v15 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(15, 1), padding=(7, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.branch_cross = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv1d(channels + 2, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=7, padding=3, groups=1, bias=True),
            nn.Sigmoid(),
        )

        self.mix = nn.Sequential(
            nn.Conv2d(channels * 4 + 1, channels, kernel_size=1, bias=False),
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.pre(x)
        v7 = self.branch_v7(base)
        v15 = self.branch_v15(base)
        cross = self.branch_cross(base)

        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        feat_row = base.mean(dim=3)
        row_ctx = torch.cat([feat_row, det_row, det_peak], dim=1)
        gate = self.row_gate(row_ctx).unsqueeze(-1)

        morph = (0.40 * v7 + 0.35 * v15 + 0.25 * cross) * (1.0 + gate)

        det_map = det_prob
        mix_gate = self.mix(torch.cat([base, v7, v15, cross, det_map], dim=1))
        fused = base + mix_gate * (morph - base)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalGlyphContrastBridge(nn.Module):
    """
    A lightweight detection-aware bridge between rectification and strip pooling.
    It computes per-row local-vs-global contrast along the height axis and uses
    detection confidence to amplify rows likely to contain connected Mongolian
    glyph structure while suppressing background drift. Height stays the
    sequence axis; width is never treated as time.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.local_h = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.global_h = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=7, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.edge_h = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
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

        base = self.pre(x)
        row_feat = base.mean(dim=3)

        local = self.local_h(row_feat)
        global_ctx = self.global_h(row_feat)
        edge = torch.abs(self.edge_h(row_feat))
        contrast = local - global_ctx

        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        edge_energy = edge.mean(dim=1)

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    contrast,
                    det_row.unsqueeze(1),
                    det_peak.unsqueeze(1),
                    det_delta.unsqueeze(1),
                    edge_energy.unsqueeze(1),
                ],
                dim=1,
            )
        )

        ch_gate = self.channel_gate(row_ctx)
        mix = self.mix_gate(row_ctx)

        det_strength = (0.45 * det_row + 0.30 * det_peak + 0.15 * det_delta + 0.10 * edge_energy).clamp(0.0, 1.0)
        enhanced_row = row_feat + mix * ch_gate * (contrast + 0.35 * edge)
        enhanced_row = enhanced_row * (1.0 + 0.20 * det_strength.unsqueeze(1))

        enhanced = base + enhanced_row.unsqueeze(-1) - row_feat.unsqueeze(-1)
        out = self.out_proj(enhanced)
        return self.relu(out + identity)


class VerticalStrokePathAttention(nn.Module):
    """
    A detection-guided path attention block that propagates evidence along the
    vertical sequence axis while softly selecting among neighboring width lanes.
    It is designed for long connected Mongolian glyph strokes that drift
    laterally across rows. The module keeps height as the sequence axis and
    only performs local width mixing, making it lightweight enough for the
    5-minute budget.
    """
    def __init__(self, channels, max_dx=2):
        super().__init__()
        self.max_dx = max_dx
        num_offsets = 2 * max_dx + 1
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_context = nn.Sequential(
            nn.Conv1d(channels + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.path_logits = nn.Conv1d(hidden, num_offsets, kernel_size=1, bias=True)
        self.path_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_mix = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.merge = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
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

        base = self.pre(x)
        row_feat = base.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))

        row_ctx = self.row_context(torch.cat([row_feat, det_row, det_peak, det_delta], dim=1))
        path_w = torch.softmax(self.path_logits(row_ctx), dim=1)
        ch_gate = self.path_gate(row_ctx).unsqueeze(-1)
        row_mix = self.row_mix(row_ctx).unsqueeze(-1)

        shifted_feats = []
        for dx in range(-self.max_dx, self.max_dx + 1):
            if dx == 0:
                shifted = base
            else:
                shifted = torch.roll(base, shifts=dx, dims=3)
                if dx > 0:
                    shifted[:, :, :, :dx] = base[:, :, :, :1]
                else:
                    shifted[:, :, :, dx:] = base[:, :, :, -1:]
            shifted_feats.append(shifted)

        stacked = torch.stack(shifted_feats, dim=1)
        path_map = path_w.unsqueeze(2).unsqueeze(-1)
        path_feat = (stacked * path_map).sum(dim=1)

        det_strength = (0.50 * det_row + 0.35 * det_peak + 0.15 * (1.0 - det_delta)).clamp(0.0, 1.0)
        path_feat = base + row_mix * det_strength.unsqueeze(1).unsqueeze(-1) * ch_gate * (path_feat - base)

        fused = self.merge(torch.cat([base, path_feat, det_strength.unsqueeze(1).unsqueeze(-1).expand(-1, 1, h, w)], dim=1))
        return self.relu(fused + identity)


class VerticalColumnMixAttention(nn.Module):
    """
    Creative architectural mutation:
    After rectification, softly aggregate neighboring width columns using
    detection-guided per-row lane weights. This helps connected vertical glyph
    strokes that wobble laterally across rows while preserving height as the
    sequence axis for recognition.
    """
    def __init__(self, channels, max_dx=2):
        super().__init__()
        self.max_dx = max_dx
        self.num_offsets = 2 * max_dx + 1
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.offset_logits = nn.Conv1d(hidden, self.num_offsets, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.pre(x)
        row_feat = base.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        det_mass = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / det_mass
        det_var = (((x_coords - det_center.unsqueeze(-1)) ** 2) * det_prob.squeeze(1)).sum(dim=2) / det_mass

        row_ctx = self.row_encoder(
            torch.cat([row_feat, det_row, det_peak, det_center.unsqueeze(1), det_var.unsqueeze(1)], dim=1)
        )

        lane_w = torch.softmax(self.offset_logits(row_ctx), dim=1)
        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gate = self.row_gate(row_ctx).unsqueeze(-1)

        shifted = []
        for dx in range(-self.max_dx, self.max_dx + 1):
            if dx == 0:
                cur = base
            else:
                cur = torch.roll(base, shifts=dx, dims=3)
                if dx > 0:
                    cur[:, :, :, :dx] = base[:, :, :, :1]
                else:
                    cur[:, :, :, dx:] = base[:, :, :, -1:]
            shifted.append(cur)

        stacked = torch.stack(shifted, dim=1)
        mixed = (stacked * lane_w.unsqueeze(2).unsqueeze(-1)).sum(dim=1)

        det_strength = (0.45 * det_row + 0.35 * det_peak + 0.20 * (1.0 - det_var).unsqueeze(1)).clamp(0.0, 1.0)
        enhanced = base + row_gate * det_strength.unsqueeze(1).unsqueeze(-1) * ch_gate * (mixed - base)

        out = self.out_proj(
            torch.cat(
                [
                    base,
                    enhanced,
                    det_strength.unsqueeze(1).unsqueeze(-1).expand(-1, 1, h, w),
                ],
                dim=1,
            )
        )
        return self.relu(out + identity)


class VerticalRowMemoryRefiner(nn.Module):
    """
    Elegant mutation:
    a lightweight detection-aware bidirectional row-memory block inserted after
    strip pooling and before the CRNN. It keeps height as time, but augments
    each row token with bidirectional state propagated through a GRU-like memory
    update conditioned on detection confidence and row transitions. This helps
    connected Mongolian glyph chains whose evidence may be fragmented across
    neighboring rows after pooling.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 48)

        self.in_proj = nn.Sequential(
            nn.Linear(channels + 4, channels, bias=False),
            nn.ReLU(inplace=True),
        )

        self.state_proj = nn.Linear(channels + hidden, channels, bias=False)
        self.cand_proj = nn.Linear(channels + hidden, hidden, bias=True)
        self.upd_proj = nn.Linear(channels + hidden + 3, hidden, bias=True)
        self.reset_proj = nn.Linear(channels + hidden + 3, hidden, bias=True)

        self.out = nn.Sequential(
            nn.Linear(channels + hidden * 2 + 4, channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels, bias=True),
        )
        self.norm = nn.LayerNorm(channels)

    def _run_direction(self, x, gate_stats, reverse=False):
        b, h, c = x.shape
        hidden = self.cand_proj.out_features
        state = x.new_zeros(b, hidden)
        outputs = []

        indices = range(h - 1, -1, -1) if reverse else range(h)
        for idx in indices:
            xt = x[:, idx, :]
            gt = gate_stats[:, idx, :]

            upd = torch.sigmoid(self.upd_proj(torch.cat([xt, state, gt], dim=1)))
            reset = torch.sigmoid(self.reset_proj(torch.cat([xt, state, gt], dim=1)))
            cand = torch.tanh(self.cand_proj(torch.cat([xt, state * reset], dim=1)))
            state = (1.0 - upd) * state + upd * cand

            row_out = self.state_proj(torch.cat([xt, state], dim=1))
            outputs.append(row_out)

        if reverse:
            outputs.reverse()
        return torch.stack(outputs, dim=1)

    def forward(self, seq, det_logits):
        b, h, c = seq.shape

        det_prob = torch.sigmoid(det_logits)
        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        det_mass = det_prob.sum(dim=3).squeeze(1) / max(float(det_prob.shape[-1]), 1.0)

        grid_x = torch.linspace(-1.0, 1.0, det_prob.shape[-1], device=det_prob.device, dtype=det_prob.dtype).view(1, 1, -1)
        numer = (det_prob.squeeze(1) * grid_x).sum(dim=2)
        denom = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = numer / denom

        if det_row.shape[-1] != h:
            det_row = F.interpolate(det_row.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_peak = F.interpolate(det_peak.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_mass = F.interpolate(det_mass.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)
            det_center = F.interpolate(det_center.unsqueeze(1), size=h, mode="linear", align_corners=False).squeeze(1)

        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        center_delta = F.pad(torch.abs(det_center[:, 1:] - det_center[:, :-1]), (1, 0))
        seq_delta = torch.mean(torch.abs(seq[:, 1:] - seq[:, :-1]), dim=2)
        seq_delta = F.pad(seq_delta, (1, 0))

        stats4 = torch.stack([det_row, det_peak, det_mass, det_delta], dim=-1)
        gate_stats = torch.stack(
            [
                det_row,
                det_peak,
                (0.6 * det_delta + 0.4 * center_delta).clamp(0.0, 1.0),
            ],
            dim=-1,
        )

        x = self.in_proj(torch.cat([seq, stats4], dim=-1))
        fwd = self._run_direction(x, gate_stats, reverse=False)
        bwd = self._run_direction(x, gate_stats, reverse=True)

        transition_hint = (0.55 * seq_delta + 0.30 * det_delta + 0.15 * center_delta).clamp(0.0, 1.0)
        meta = torch.stack([det_row, det_peak, det_mass, transition_hint], dim=-1)

        fused = self.out(torch.cat([seq, fwd, bwd, meta], dim=-1))
        return self.norm(seq + fused)


class VerticalConfidenceRibbonAttention(nn.Module):
    """
    Elegant architectural mutation:
    a detection-guided vertical ribbon attention block over the shared FPN map.
    It builds a per-row confidence ribbon from both visual features and current
    detection logits, then softly reweights long vertical stroke channels and
    amplifies likely text rows across all width positions. This is lightweight,
    preserves height as the sequence axis, and directly targets vertically
    connected Mongolian glyph chains on noisy backgrounds.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=11, padding=5, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.vert_context = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(9, 1), padding=(4, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.pre(x)
        feat_row = base.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))
        energy = base.abs().mean(dim=1).mean(dim=2, keepdim=False).unsqueeze(1).expand(-1, 1, h)

        row_ctx = self.row_encoder(torch.cat([feat_row, det_row, det_peak, det_delta, energy], dim=1))
        row_gate = self.row_gate(row_ctx).unsqueeze(-1)
        channel_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        ribbon_strength = (0.45 * det_row + 0.30 * det_peak + 0.15 * energy + 0.10 * (1.0 - det_delta)).clamp(0.0, 1.0)
        ribbon = row_gate * ribbon_strength.unsqueeze(-1)

        vert = self.vert_context(base)
        enhanced = base + ribbon * channel_gate * vert

        mix_gate = self.mix(
            torch.cat(
                [
                    base,
                    enhanced,
                    ribbon.expand(-1, 1, h, w),
                ],
                dim=1,
            )
        )
        fused = base + mix_gate * (enhanced - base)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalScaleAwareRibbonGate(nn.Module):
    """
    New elegant mutation:
    fuse multi-scale FPN evidence with a detection-aware per-row gate before
    the final detector/recognizer heads. This adaptively chooses whether each
    vertical row should trust fine p2 details or coarser p3/p4 context, which
    is especially useful for thin connected Mongolian strokes on noisy archive
    backgrounds. Height remains the sequence axis throughout.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.scale_embed = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels * 3 + 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.scale_logits = nn.Conv1d(hidden, 3, kernel_size=1, bias=True)
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_gate = nn.Sequential(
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

    def forward(self, p2, p3, p4, det_logits):
        identity = p2
        b, c, h, w = p2.shape

        if p3.shape[-2:] != (h, w):
            p3 = F.interpolate(p3, size=(h, w), mode="nearest")
        if p4.shape[-2:] != (h, w):
            p4 = F.interpolate(p4, size=(h, w), mode="nearest")

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.scale_embed(torch.cat([p2, p3, p4], dim=1))

        row_p2 = p2.mean(dim=3)
        row_p3 = p3.mean(dim=3)
        row_p4 = p4.mean(dim=3)
        det_row = det_prob.mean(dim=3)
        det_peak = det_prob.amax(dim=3)
        det_delta = F.pad(torch.abs(det_row[:, :, 1:] - det_row[:, :, :-1]), (1, 0))

        row_ctx = self.row_encoder(torch.cat([row_p2, row_p3, row_p4, det_row, det_peak, det_delta], dim=1))
        scale_w = torch.softmax(self.scale_logits(row_ctx), dim=1)
        channel_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gate = self.row_gate(row_ctx).unsqueeze(-1)

        scales = torch.stack([p2, p3, p4], dim=1)
        scale_map = scale_w.unsqueeze(2).unsqueeze(-1)
        mixed = (scales * scale_map).sum(dim=1)

        det_strength = (0.50 * det_row + 0.30 * det_peak + 0.20 * (1.0 - det_delta)).clamp(0.0, 1.0)
        enhanced = base + row_gate * det_strength.unsqueeze(1).unsqueeze(-1) * channel_gate * (mixed - base)

        mix_gate = self.mix(
            torch.cat(
                [
                    base,
                    enhanced,
                    det_strength.unsqueeze(1).unsqueeze(-1).expand(-1, 1, h, w),
                ],
                dim=1,
            )
        )
        fused = base + mix_gate * (enhanced - base)
        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalStrokeTopologyGate(nn.Module):
    """
    Elegant new mutation:
    a detection-aware topology gate over the shared FPN map that explicitly
    models vertical continuity, row-to-row transitions, and per-row width
    concentration before the final recognition branch. It strengthens rows that
    belong to long connected Mongolian glyph chains while suppressing rows with
    diffuse or unstable lateral support. Height remains the only sequence axis.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.local_v = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.long_v = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=17, padding=8, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.cross_w = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.row_gate = nn.Sequential(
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.pre(x)
        row_feat = base.mean(dim=3)

        local = self.local_v(row_feat)
        long_ctx = self.long_v(row_feat)
        lateral = self.cross_w(base).mean(dim=3)

        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        det_mass = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / det_mass
        det_var = (((x_coords - det_center.unsqueeze(-1)) ** 2) * det_prob.squeeze(1)).sum(dim=2) / det_mass

        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        center_delta = F.pad(torch.abs(det_center[:, 1:] - det_center[:, :-1]), (1, 0))
        continuity = (1.0 - (0.65 * det_delta + 0.35 * center_delta).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        focus = (1.0 - det_var.clamp(0.0, 1.0)).clamp(0.0, 1.0)

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    row_feat,
                    det_row.unsqueeze(1),
                    det_peak.unsqueeze(1),
                    continuity.unsqueeze(1),
                    focus.unsqueeze(1),
                    center_delta.unsqueeze(1),
                ],
                dim=1,
            )
        )

        ch_gate = self.channel_gate(row_ctx).unsqueeze(-1)
        row_gate = self.row_gate(row_ctx).unsqueeze(-1)

        topo_row = 0.45 * local + 0.35 * long_ctx + 0.20 * lateral
        topo_strength = (0.35 * det_row + 0.20 * det_peak + 0.25 * continuity + 0.20 * focus).clamp(0.0, 1.0)
        topo_row = row_feat + row_gate * ch_gate.squeeze(-1) * topo_strength.unsqueeze(1) * (topo_row - row_feat)
        topo_map = base + topo_row.unsqueeze(-1) - row_feat.unsqueeze(-1)

        mix_gate = self.mix(
            torch.cat(
                [
                    base,
                    topo_map,
                    topo_strength.view(b, 1, h, 1).expand(-1, 1, h, w),
                ],
                dim=1,
            )
        )
        fused = base + mix_gate * (topo_map - base)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class VerticalStrokeDensityCalibrator(nn.Module):
    """
    Single new architectural mutation:
    a lightweight detection-guided calibrator inserted after morphology/path/ribbon
    refinement and before the final recognition-sensitive topology stage.
    It estimates per-row vertical stroke density from both visual evidence and
    detection confidence, then softly boosts rows whose connected-stroke profile
    matches vertical Mongolian glyph chains while suppressing diffuse archive noise.
    """
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 24)

        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.vert_local = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.vert_long = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=13, padding=6, groups=channels, bias=False),
            nn.ReLU(inplace=True),
        )
        self.lateral_probe = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.row_encoder = nn.Sequential(
            nn.Conv1d(channels + 5, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=9, padding=4, groups=hidden, bias=False),
            nn.ReLU(inplace=True),
        )

        self.row_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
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

    def forward(self, x, det_logits):
        identity = x
        b, c, h, w = x.shape

        det_prob = torch.sigmoid(det_logits)
        if det_prob.shape[-2:] != (h, w):
            det_prob = F.interpolate(det_prob, size=(h, w), mode="bilinear", align_corners=False)

        base = self.pre(x)
        row_feat = base.mean(dim=3)

        local = self.vert_local(row_feat)
        long_ctx = self.vert_long(row_feat)
        lateral = self.lateral_probe(base).mean(dim=3)

        det_row = det_prob.mean(dim=3).squeeze(1)
        det_peak = det_prob.amax(dim=3).squeeze(1)
        det_mass = det_prob.sum(dim=3).squeeze(1) / max(float(w), 1.0)

        x_coords = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        denom = det_prob.squeeze(1).sum(dim=2).clamp_min(1e-4)
        det_center = (det_prob.squeeze(1) * x_coords).sum(dim=2) / denom
        det_var = (((x_coords - det_center.unsqueeze(-1)) ** 2) * det_prob.squeeze(1)).sum(dim=2) / denom

        det_delta = F.pad(torch.abs(det_row[:, 1:] - det_row[:, :-1]), (1, 0))
        focus = (1.0 - det_var.clamp(0.0, 1.0)).clamp(0.0, 1.0)

        row_ctx = self.row_encoder(
            torch.cat(
                [
                    row_feat,
                    det_row.unsqueeze(1),
                    det_peak.unsqueeze(1),
                    det_mass.unsqueeze(1),
                    focus.unsqueeze(1),
                    det_delta.unsqueeze(1),
                ],
                dim=1,
            )
        )

        row_gate = self.row_gate(row_ctx).unsqueeze(-1)
        channel_gate = self.channel_gate(row_ctx).unsqueeze(-1)

        stroke_density = 0.40 * local + 0.35 * long_ctx + 0.25 * lateral
        density_strength = (0.30 * det_row + 0.25 * det_peak + 0.20 * det_mass + 0.15 * focus + 0.10 * (1.0 - det_delta)).clamp(0.0, 1.0)

        enhanced_row = row_feat + row_gate * channel_gate.squeeze(-1) * density_strength.unsqueeze(1) * (stroke_density - row_feat)
        enhanced_map = base + enhanced_row.unsqueeze(-1) - row_feat.unsqueeze(-1)

        mix_gate = self.mix(
            torch.cat(
                [
                    base,
                    enhanced_map,
                    density_strength.view(b, 1, h, 1).expand(-1, 1, h, w),
                ],
                dim=1,
            )
        )
        fused = base + mix_gate * (enhanced_map - base)

        out = self.out_proj(fused)
        return self.relu(out + identity)


class CRNNRecognizer(nn.Module):
    def __init__(self, in_dim, hidden=160, num_classes=NUM_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, seq):
        y, _ = self.lstm(seq)
        return self.fc(y)


class SimpleFPNTextDetector(nn.Module):
    def __init__(self, base=48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            AsymConvBlock(base, base),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(base, base * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(inplace=True),
            AsymConvBlock(base * 2, base * 2),
            AsymConvBlock(base * 2, base * 2),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(inplace=True),
            AsymConvBlock(base * 4, base * 4),
            AsymConvBlock(base * 4, base * 4),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(base * 4, base * 6, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base * 6),
            nn.ReLU(inplace=True),
            AsymConvBlock(base * 6, base * 6),
        )

        fpn_c = base * 2
        self.lat2 = nn.Conv2d(base * 2, fpn_c, kernel_size=1)
        self.lat3 = nn.Conv2d(base * 4, fpn_c, kernel_size=1)
        self.lat4 = nn.Conv2d(base * 6, fpn_c, kernel_size=1)

        self.out2 = AsymConvBlock(fpn_c, fpn_c)
        self.out3 = AsymConvBlock(fpn_c, fpn_c)
        self.out4 = AsymConvBlock(fpn_c, fpn_c)

        self.fpn_attention = VerticalTripletAttention(fpn_c)
        self.scale_ribbon_gate = VerticalScaleAwareRibbonGate(fpn_c)

        self.det_head = nn.Sequential(
            AsymConvBlock(fpn_c, fpn_c),
            nn.Conv2d(fpn_c, 1, kernel_size=1),
        )

        self.morph_context = VerticalMorphologicalContext(fpn_c)
        self.stroke_path = VerticalStrokePathAttention(fpn_c, max_dx=2)
        self.ribbon_attention = VerticalConfidenceRibbonAttention(fpn_c)
        self.stroke_density = VerticalStrokeDensityCalibrator(fpn_c)
        self.stroke_topology = VerticalStrokeTopologyGate(fpn_c)

        self.rec_proj = nn.Sequential(
            AsymConvBlock(fpn_c, fpn_c),
            nn.Conv2d(fpn_c, fpn_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_c),
            nn.ReLU(inplace=True),
        )

        self.rectifier = VerticalLineDescriptorSTN(fpn_c)
        self.column_mix = VerticalColumnMixAttention(fpn_c, max_dx=2)
        self.glyph_bridge = VerticalGlyphContrastBridge(fpn_c)
        self.strip_pool = VerticalBoundaryAlignedStripPooling(fpn_c)
        self.token_refiner = VerticalDetectionAwareStripTokenRefiner(fpn_c)
        self.row_memory = VerticalRowMemoryRefiner(fpn_c)
        self.recognizer = CRNNRecognizer(fpn_c, hidden=160, num_classes=NUM_CLASSES)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        p4 = self.out4(p4)
        p3 = self.out3(p3)
        p2 = self.out2(p2)

        fused = p2 + F.interpolate(p3, size=p2.shape[-2:], mode="nearest") + F.interpolate(p4, size=p2.shape[-2:], mode="nearest")
        fused = self.fpn_attention(fused)

        det_logits = self.det_head(fused)
        fused = self.scale_ribbon_gate(p2, p3, p4, det_logits)

        det_logits = self.det_head(fused)

        fused = self.morph_context(fused, det_logits)
        fused = self.stroke_path(fused, det_logits)
        fused = self.ribbon_attention(fused, det_logits)
        fused = self.stroke_density(fused, det_logits)
        fused = self.stroke_topology(fused, det_logits)
        det_logits = self.det_head(fused)

        rec_feat = self.rec_proj(fused)
        rec_feat = self.rectifier(rec_feat, det_logits)
        rec_feat = self.column_mix(rec_feat, det_logits)
        rec_feat = self.glyph_bridge(rec_feat, det_logits)
        seq = self.strip_pool(rec_feat, det_logits)
        seq = self.token_refiner(seq, det_logits)
        seq = self.row_memory(seq, det_logits)
        rec_logits = self.recognizer(seq)
        return det_logits, rec_logits


def dice_loss_with_logits(logits, targets):
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(1, 2, 3))
    den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
    return 1.0 - (num / den).mean()


def focal_bce_with_logits(logits, targets, alpha=0.75, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - pt) ** gamma) * bce
    return loss.mean()


def detection_loss(logits, targets):
    return 0.6 * focal_bce_with_logits(logits, targets) + 0.4 * dice_loss_with_logits(logits, targets)


def ctc_greedy_decode(logits):
    pred = logits.argmax(dim=-1)
    out = []
    for seq in pred:
        tokens = []
        prev = -1
        for t in seq.tolist():
            if t != 0 and t != prev:
                tokens.append(t)
            prev = t
        out.append(tokens)
    return out


def sequence_loss(logits, targets, target_lengths):
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
    input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=logits.device)
    flat_targets = torch.cat([t[:l] for t, l in zip(targets, target_lengths)], dim=0)
    return F.ctc_loss(log_probs, flat_targets, input_lengths, target_lengths, blank=0, zero_infinity=True)


def collate_to_device(batch, device):
    images = torch.stack([item["image"] for item in batch]).to(device)
    det_targets = torch.stack([item["heatmap"] for item in batch]).to(device)
    seq_targets = [item["labels"].to(device) for item in batch]
    seq_lengths = torch.tensor([len(x) for x in seq_targets], dtype=torch.long, device=device)
    return images, det_targets, seq_targets, seq_lengths


def move_targets_list(seq_targets, device):
    out = []
    for t in seq_targets:
        if isinstance(t, torch.Tensor):
            out.append(t.to(device).long())
        else:
            out.append(torch.tensor(t, device=device, dtype=torch.long))
    lengths = torch.tensor([len(t) for t in out], device=device, dtype=torch.long)
    return out, lengths


def unpack_dataloaders(dl_out):
    if isinstance(dl_out, (list, tuple)):
        if len(dl_out) >= 2:
            return dl_out[0], dl_out[1]
    raise ValueError("make_dataloader() must return at least train_loader and val_loader")


def parse_batch(batch, device):
    if isinstance(batch, dict):
        images = batch["image"].to(device)
        det_targets = batch["heatmap"].to(device)
        labels = batch["labels"]
        seq_targets, seq_lengths = move_targets_list(labels, device)
        return images, det_targets, seq_targets, seq_lengths

    if isinstance(batch, (list, tuple)) and len(batch) > 0 and isinstance(batch[0], dict):
        return collate_to_device(batch, device)

    if isinstance(batch, (list, tuple)) and len(batch) >= 3:
        images = batch[0].to(device)
        det_targets = batch[1].to(device)
        seq_targets, seq_lengths = move_targets_list(batch[2], device)
        return images, det_targets, seq_targets, seq_lengths

    raise TypeError("Unsupported batch format")


@torch.no_grad()
def quick_val(model, val_loader, device, max_batches=12):
    model.eval()
    total_det = 0.0
    total_ctc = 0.0
    n = 0
    for batch in val_loader:
        if n >= max_batches:
            break
        images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)

        det_logits, rec_logits = model(images)
        det_targets_rs = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
        total_det += float(detection_loss(det_logits, det_targets_rs).item())
        total_ctc += float(sequence_loss(rec_logits, seq_targets, seq_lengths).item())
        n += 1
    if n == 0:
        return 0.0
    return total_det / n + total_ctc / n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    dl_out = make_dataloader()
    train_loader, val_loader = unpack_dataloaders(dl_out)

    model = SimpleFPNTextDetector(base=48).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start = time.time()
    deadline = start + 300.0
    step = 0
    best_val = float("inf")

    while time.time() < deadline - 20:
        model.train()
        for batch in train_loader:
            if time.time() >= deadline - 20:
                break

            images, det_targets, seq_targets, seq_lengths = parse_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                det_logits, rec_logits = model(images)
                det_targets_rs = F.interpolate(det_targets, size=det_logits.shape[-2:], mode="nearest")
                loss_det = detection_loss(det_logits, det_targets_rs)
                loss_rec = sequence_loss(rec_logits, seq_targets, seq_lengths)
                loss = loss_det + 1.15 * loss_rec

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            step += 1

            if step % 80 == 0:
                val_proxy = quick_val(model, val_loader, device, max_batches=10)
                best_val = min(best_val, val_proxy)

    model.eval()
    metrics = evaluate(model, val_loader, device=device)

    if isinstance(metrics, dict):
        if "val_bpb" in metrics:
            val_bpb = float(metrics["val_bpb"])
        else:
            f_measure = float(metrics.get("f_measure", metrics.get("F_Measure", 0.0)))
            word_acc = float(metrics.get("word_accuracy", metrics.get("Word_Accuracy", 0.0)))
            val_bpb = (1.0 - f_measure) + (1.0 - word_acc)
    else:
        val_bpb = float(metrics)

    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    print(f"val_bpb: {val_bpb:.6f}")
    print(f"peak_vram_mb: {peak_vram_mb:.1f}")


if __name__ == "__main__":
    main()