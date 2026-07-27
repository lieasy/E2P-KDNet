from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 16, stride: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.stride = stride
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.stride == 1 and out.shape[-1] > x.shape[-1]:
            out = out[..., : x.shape[-1]]
        return out


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 16, groups: int = 4, dropout: float = 0.1, downsample: bool = False) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.MaxPool1d(2) if downsample else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        min_len = min(out.shape[-1], residual.shape[-1])
        out = out[..., :min_len]
        residual = residual[..., :min_len]
        return F.relu(out + residual, inplace=True)


class ModalityBackbone(nn.Module):
    def __init__(self, base_channels: int = 32, blocks: int = 8, dropout: float = 0.2, groups: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(1, base_channels, dropout=dropout / 2),
            ConvBNAct(base_channels, base_channels, dropout=dropout / 2),
        )
        layers: list[nn.Module] = []
        for idx in range(blocks):
            layers.append(ResBlock1D(base_channels, dropout=dropout, groups=groups, downsample=idx % 2 == 1))
        self.blocks = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        out = self.stem(x)
        features.append(out)
        for block in self.blocks:
            out = block(out)
            features.append(out)
        return features


class RegionAwareFusion(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.2) -> None:
        super().__init__()
        hidden = max(channels // 4, 8)
        self.temporal_gate = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=16, padding=8),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 2, kernel_size=1),
            nn.Sigmoid(),
        )
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels * 2),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, dropout=dropout),
            ResBlock1D(channels, kernel_size=16, dropout=dropout),
        )

    def forward(self, ecg: torch.Tensor, pcg: torch.Tensor) -> torch.Tensor:
        min_len = min(ecg.shape[-1], pcg.shape[-1])
        ecg = ecg[..., :min_len]
        pcg = pcg[..., :min_len]
        cat = torch.cat([ecg, pcg], dim=1)
        temporal = self.temporal_gate(cat)
        if temporal.shape[-1] > min_len:
            temporal = temporal[..., :min_len]
        ecg_weighted = ecg * temporal[:, 0:1]
        pcg_weighted = pcg * temporal[:, 1:2]
        avg_pool = cat.mean(dim=-1)
        max_pool = cat.amax(dim=-1)
        channel = self.channel_mlp(avg_pool + max_pool).unsqueeze(-1)
        ecg_channel = channel[:, : ecg.shape[1]]
        pcg_channel = channel[:, ecg.shape[1] :]
        fused = torch.cat([ecg_weighted * ecg_channel, pcg_weighted * pcg_channel], dim=1)
        return self.project(fused)


class CrossModalGIIF(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.1, max_tokens: int = 160) -> None:
        super().__init__()
        self.max_tokens = max_tokens
        self.ecg_to_pcg = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.pcg_to_ecg = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.out = ConvBNAct(channels * 2, channels, kernel_size=1, dropout=dropout)

    def forward(self, ecg: torch.Tensor, pcg: torch.Tensor) -> torch.Tensor:
        min_len = min(ecg.shape[-1], pcg.shape[-1])
        ecg = ecg[..., :min_len]
        pcg = pcg[..., :min_len]
        if min_len > self.max_tokens:
            ecg = F.adaptive_max_pool1d(ecg, self.max_tokens)
            pcg = F.adaptive_max_pool1d(pcg, self.max_tokens)
        ecg_seq = ecg.transpose(1, 2)
        pcg_seq = pcg.transpose(1, 2)
        ecg_cross, _ = self.ecg_to_pcg(ecg_seq, pcg_seq, pcg_seq, need_weights=False)
        pcg_cross, _ = self.pcg_to_ecg(pcg_seq, ecg_seq, ecg_seq, need_weights=False)
        ecg_out = ecg_cross.transpose(1, 2) + self.alpha * ecg
        pcg_out = pcg_cross.transpose(1, 2) + self.gamma * pcg
        return self.out(torch.cat([ecg_out, pcg_out], dim=1))


class OutputHead(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x).unsqueeze(-1)


class Res2NetBlock1D(nn.Module):
    """1D Res2Net-style block used by the stronger PCG-only baseline."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 16,
        scales: int = 4,
        dropout: float = 0.2,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.scales = max(scales, 2)
        width = max(out_channels // self.scales, 8)
        self.out_channels = out_channels
        self.width = width
        hidden_channels = width * self.scales
        self.pre = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        padding = kernel_size // 2
        self.scale_convs = nn.ModuleList(
            [
                ConvBNAct(width, width, kernel_size=kernel_size, dropout=dropout)
                for _ in range(self.scales - 1)
            ]
        )
        self.post = nn.Sequential(
            nn.Conv1d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            SEBlock1D(out_channels),
        )
        if stride > 1:
            self.downsample = nn.MaxPool1d(stride)
        else:
            self.downsample = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False), nn.BatchNorm1d(out_channels))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(self.downsample(x))
        out = self.pre(self.downsample(x))
        splits = torch.split(out, self.width, dim=1)
        pieces = [splits[0]]
        previous = splits[1]
        pieces.append(self.scale_convs[0](previous))
        for idx in range(2, self.scales):
            previous = splits[idx] + pieces[-1]
            pieces.append(self.scale_convs[idx - 1](previous))
        out = torch.cat(pieces, dim=1)
        out = self.post(out)
        min_len = min(out.shape[-1], residual.shape[-1])
        return F.relu(out[..., :min_len] + residual[..., :min_len], inplace=True)


class DensePCGBackbone(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        blocks: int = 8,
        dropout: float = 0.2,
        scales: int = 4,
        max_channels: int = 128,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(1, base_channels, kernel_size=16, dropout=dropout / 2),
            ConvBNAct(base_channels, base_channels, kernel_size=16, dropout=dropout / 2),
            ConvBNAct(base_channels, base_channels, kernel_size=1, dropout=dropout / 2),
        )
        layers: list[nn.Module] = []
        channels: list[int] = [base_channels]
        in_channels = base_channels
        for idx in range(blocks):
            out_channels = min(base_channels * (2 ** (idx // 2)), max_channels)
            stride = 2 if idx % 2 == 1 else 1
            layers.append(Res2NetBlock1D(in_channels, out_channels, scales=scales, dropout=dropout, stride=stride))
            in_channels = out_channels
            channels.append(out_channels)
        self.blocks = nn.ModuleList(layers)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        out = self.stem(x)
        features.append(out)
        for block in self.blocks:
            out = block(out)
            features.append(out)
        return features


class DenseMultiLevelFusion(nn.Module):
    def __init__(self, feature_channels: list[int], out_channels: int, dropout: float = 0.2, scales: int = 4) -> None:
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Sequential(nn.Conv1d(channels, out_channels, kernel_size=1, bias=False), nn.BatchNorm1d(out_channels), nn.ReLU(inplace=True)) for channels in feature_channels]
        )
        merged_channels = out_channels * len(feature_channels)
        self.fusion = nn.Sequential(
            nn.Conv1d(merged_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            Res2NetBlock1D(out_channels, out_channels, scales=scales, dropout=dropout),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_len = min(feature.shape[-1] for feature in features)
        projected = []
        for feature, projection in zip(features, self.projections):
            projected.append(projection(F.adaptive_max_pool1d(feature, target_len)))
        return self.fusion(torch.cat(projected, dim=1))


class LGC2NetTorch(nn.Module):
    """PyTorch LGC2-style hierarchical ECG/PCG fusion model.

    Input shape is [batch, 2, 4, 2560], where modality order is ECG, PCG and
    location order is APEX, LLSB, LUSB, RUSB.
    """

    def __init__(
        self,
        base_channels: int = 32,
        blocks: int = 8,
        dropout: float = 0.2,
        groups: int = 4,
        heads: int = 4,
        attention_tokens: int = 160,
        locations: int = 4,
    ) -> None:
        super().__init__()
        self.locations = locations
        self.ecg_backbone = ModalityBackbone(base_channels, blocks, dropout, groups)
        self.pcg_backbone = ModalityBackbone(base_channels, blocks, dropout, groups)
        self.region_fusion = RegionAwareFusion(base_channels, dropout)
        self.cross_fusion = CrossModalGIIF(base_channels, heads=heads, dropout=dropout, max_tokens=attention_tokens)
        self.location_refine = ResBlock1D(base_channels, dropout=dropout, groups=groups)
        self.shared = nn.Sequential(
            ConvBNAct(base_channels * locations, base_channels * locations, kernel_size=1, dropout=dropout),
            ResBlock1D(base_channels * locations, dropout=dropout, groups=groups),
            ConvBNAct(base_channels * locations, base_channels, kernel_size=1, dropout=dropout),
        )
        self.global_fusion = nn.Sequential(
            ConvBNAct(base_channels * (locations + 1), 256, kernel_size=1, dropout=dropout),
            ResBlock1D(256, dropout=dropout, groups=groups),
        )
        self.location_heads = nn.ModuleList([OutputHead(base_channels, dropout) for _ in range(locations)])
        self.shared_head = OutputHead(base_channels, dropout)
        self.global_head = OutputHead(256, dropout)

    def _forward_impl(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        location_features: list[torch.Tensor] = []
        high_level_features: list[torch.Tensor] = []
        if x.shape[2] != self.locations:
            raise ValueError(f"Expected {self.locations} locations, got input shape {tuple(x.shape)}")
        for loc in range(self.locations):
            ecg = x[:, 0, loc, :].unsqueeze(1)
            pcg = x[:, 1, loc, :].unsqueeze(1)
            ecg_features = self.ecg_backbone(ecg)
            pcg_features = self.pcg_backbone(pcg)
            local = self.region_fusion(ecg_features[0], pcg_features[0])
            cross = self.cross_fusion(ecg_features[-1], pcg_features[-1])
            min_len = min(local.shape[-1], cross.shape[-1])
            if local.shape[-1] != min_len:
                local = F.adaptive_max_pool1d(local, min_len)
            if cross.shape[-1] != min_len:
                cross = F.adaptive_max_pool1d(cross, min_len)
            fused = self.location_refine(local + cross)
            location_features.append(fused)
            high_level_features.append(cross)

        min_len = min(feature.shape[-1] for feature in high_level_features)
        shared_input = torch.cat([F.adaptive_max_pool1d(feature, min_len) for feature in high_level_features], dim=1)
        shared = self.shared(shared_input)
        global_len = min(shared.shape[-1], *(feature.shape[-1] for feature in location_features))
        global_input = torch.cat(
            [F.adaptive_max_pool1d(feature, global_len) for feature in location_features]
            + [F.adaptive_max_pool1d(shared, global_len)],
            dim=1,
        )
        global_feature = self.global_fusion(global_input)

        outputs = [self.global_head(global_feature)]
        outputs.extend(head(feature) for head, feature in zip(self.location_heads, location_features))
        outputs.append(self.shared_head(shared))
        features = {
            "global": global_feature,
            "shared": shared,
            "locations": torch.stack([F.adaptive_max_pool1d(feature, global_len) for feature in location_features], dim=1),
        }
        return outputs, features

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs, _features = self._forward_impl(x)
        return outputs

    def forward_with_features(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        return self._forward_impl(x)


class SingleModalityLGC2NetTorch(nn.Module):
    """Single-modality LGC2-style model with the same multi-location heads."""

    def __init__(
        self,
        base_channels: int = 32,
        blocks: int = 8,
        dropout: float = 0.2,
        groups: int = 4,
        heads: int = 4,
        attention_tokens: int = 160,
        locations: int = 4,
        modality_index: int = 1,
        modality_name: str = "PCG",
    ) -> None:
        super().__init__()
        _ = heads, attention_tokens
        self.locations = locations
        self.modality_index = modality_index
        self.modality_name = modality_name
        self.backbone = ModalityBackbone(base_channels, blocks, dropout, groups)
        self.location_refine = ResBlock1D(base_channels, dropout=dropout, groups=groups)
        self.shared = nn.Sequential(
            ConvBNAct(base_channels * locations, base_channels * locations, kernel_size=1, dropout=dropout),
            ResBlock1D(base_channels * locations, dropout=dropout, groups=groups),
            ConvBNAct(base_channels * locations, base_channels, kernel_size=1, dropout=dropout),
        )
        self.global_fusion = nn.Sequential(
            ConvBNAct(base_channels * (locations + 1), 256, kernel_size=1, dropout=dropout),
            ResBlock1D(256, dropout=dropout, groups=groups),
        )
        self.location_heads = nn.ModuleList([OutputHead(base_channels, dropout) for _ in range(locations)])
        self.shared_head = OutputHead(base_channels, dropout)
        self.global_head = OutputHead(256, dropout)

    def _forward_impl(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        if x.ndim == 4:
            signal = x[:, self.modality_index, :, :] if x.shape[1] > self.modality_index else x[:, 0, :, :]
        elif x.ndim == 3:
            signal = x
        else:
            raise ValueError(f"Expected [B,2,L,T], [B,1,L,T], or [B,L,T], got {tuple(x.shape)}")
        if signal.shape[1] != self.locations:
            raise ValueError(f"Expected {self.locations} {self.modality_name} locations, got input shape {tuple(x.shape)}")

        location_features: list[torch.Tensor] = []
        for loc in range(self.locations):
            loc_signal = signal[:, loc, :].unsqueeze(1)
            features = self.backbone(loc_signal)
            fused = self.location_refine(features[-1])
            location_features.append(fused)

        min_len = min(feature.shape[-1] for feature in location_features)
        shared_input = torch.cat([F.adaptive_max_pool1d(feature, min_len) for feature in location_features], dim=1)
        shared = self.shared(shared_input)
        global_len = min(shared.shape[-1], *(feature.shape[-1] for feature in location_features))
        global_input = torch.cat(
            [F.adaptive_max_pool1d(feature, global_len) for feature in location_features]
            + [F.adaptive_max_pool1d(shared, global_len)],
            dim=1,
        )
        global_feature = self.global_fusion(global_input)
        outputs = [self.global_head(global_feature)]
        outputs.extend(head(feature) for head, feature in zip(self.location_heads, location_features))
        outputs.append(self.shared_head(shared))
        features = {
            "global": global_feature,
            "shared": shared,
            "locations": torch.stack([F.adaptive_max_pool1d(feature, global_len) for feature in location_features], dim=1),
        }
        return outputs, features

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs, _features = self._forward_impl(x)
        return outputs

    def forward_with_features(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        return self._forward_impl(x)


class ECGOnlyLGC2NetTorch(SingleModalityLGC2NetTorch):
    """ECG-only baseline with the LGC2 multi-location, multi-head structure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("modality_index", 0)
        kwargs.setdefault("modality_name", "ECG")
        super().__init__(*args, **kwargs)


class PCGOnlyLGC2NetTorch(SingleModalityLGC2NetTorch):
    """PCG-only baseline/student with the LGC2 multi-location, multi-head structure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("modality_index", 1)
        kwargs.setdefault("modality_name", "PCG")
        super().__init__(*args, **kwargs)


class PCGOnlyRes2NetDenseTorch(nn.Module):
    """Res2Net-dense PCG-only backbone used by the main student.

    It uses a Res2Net-style multi-scale backbone, dense multi-level fusion per
    auscultation location, channel-shared fusion across four locations, and the
    same global/location/shared multi-head outputs used by LGC2.
    """

    def __init__(
        self,
        base_channels: int = 32,
        blocks: int = 8,
        dropout: float = 0.25,
        groups: int = 4,
        heads: int = 4,
        attention_tokens: int = 160,
        locations: int = 4,
        scales: int = 4,
        max_channels: int = 128,
    ) -> None:
        super().__init__()
        _ = groups, heads, attention_tokens
        self.locations = locations
        self.backbone = DensePCGBackbone(base_channels, blocks, dropout, scales=scales, max_channels=max_channels)
        fusion_channels = min(base_channels * 2, max_channels)
        self.location_fusion = DenseMultiLevelFusion(self.backbone.channels, fusion_channels, dropout=dropout, scales=scales)
        self.location_refine = Res2NetBlock1D(fusion_channels, fusion_channels, dropout=dropout, scales=scales)
        self.shared = nn.Sequential(
            ConvBNAct(fusion_channels * locations, fusion_channels * locations, kernel_size=1, dropout=dropout),
            Res2NetBlock1D(fusion_channels * locations, fusion_channels * locations, dropout=dropout, scales=scales),
            ConvBNAct(fusion_channels * locations, fusion_channels, kernel_size=1, dropout=dropout),
            SEBlock1D(fusion_channels),
        )
        global_channels = max(256, fusion_channels * 2)
        self.global_fusion = nn.Sequential(
            ConvBNAct(fusion_channels * (locations + 1), global_channels, kernel_size=1, dropout=dropout),
            Res2NetBlock1D(global_channels, global_channels, dropout=dropout, scales=scales),
        )
        self.location_heads = nn.ModuleList([OutputHead(fusion_channels, dropout) for _ in range(locations)])
        self.shared_head = OutputHead(fusion_channels, dropout)
        self.global_head = OutputHead(global_channels, dropout)

    def _forward_impl(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        if x.ndim == 4:
            pcg = x[:, 1, :, :] if x.shape[1] > 1 else x[:, 0, :, :]
        elif x.ndim == 3:
            pcg = x
        else:
            raise ValueError(f"Expected [B,2,L,T], [B,1,L,T], or [B,L,T], got {tuple(x.shape)}")
        if pcg.shape[1] != self.locations:
            raise ValueError(f"Expected {self.locations} PCG locations, got input shape {tuple(x.shape)}")

        location_features: list[torch.Tensor] = []
        for loc in range(self.locations):
            loc_signal = pcg[:, loc, :].unsqueeze(1)
            features = self.backbone(loc_signal)
            fused = self.location_fusion(features)
            location_features.append(self.location_refine(fused))

        shared_len = min(feature.shape[-1] for feature in location_features)
        shared_input = torch.cat([F.adaptive_max_pool1d(feature, shared_len) for feature in location_features], dim=1)
        shared = self.shared(shared_input)
        global_len = min(shared.shape[-1], *(feature.shape[-1] for feature in location_features))
        global_input = torch.cat(
            [F.adaptive_max_pool1d(feature, global_len) for feature in location_features]
            + [F.adaptive_max_pool1d(shared, global_len)],
            dim=1,
        )
        global_feature = self.global_fusion(global_input)
        outputs = [self.global_head(global_feature)]
        outputs.extend(head(feature) for head, feature in zip(self.location_heads, location_features))
        outputs.append(self.shared_head(shared))
        features = {
            "global": global_feature,
            "shared": shared,
            "locations": torch.stack([F.adaptive_max_pool1d(feature, global_len) for feature in location_features], dim=1),
        }
        return outputs, features

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs, _features = self._forward_impl(x)
        return outputs

    def forward_with_features(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        return self._forward_impl(x)


def lgc2_ensemble_logits(outputs: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(outputs, dim=0).mean(dim=0)


def load_lgc2_split(root: str | Path, split: str, mmap_mode: str | None = "r") -> dict[str, Any]:
    root = Path(root)
    arrays = {
        "x": np.load(root / "segments" / f"{split}_x.npy", mmap_mode=mmap_mode),
        "labels": np.load(root / "segments" / f"{split}_labels.npy", mmap_mode=mmap_mode),
    }
    return arrays
