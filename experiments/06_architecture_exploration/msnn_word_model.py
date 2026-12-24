"""d'Ascoli geometry branches fused with the established MSNN word classifier."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neuraltrain.models.common import ChannelMerger


class SpatialFilter(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        self.norm_in = nn.GroupNorm(in_channels, in_channels)
        self.projection = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm_out = nn.GroupNorm(min(8, out_channels), out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm_in(x)
        return self.dropout(self.activation(self.norm_out(self.projection(x))))


class DilatedResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        dropout: float,
        kernel_size: int = 5,
        groups: int = 8,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=padding, dilation=dilation
        )
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dropout(self.activation(self.norm1(self.conv1(x))))
        x = self.norm2(self.conv2(x))
        return self.activation(x + residual)


class AttentionPool1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = x.transpose(1, 2)
        weights = self.score(sequence).softmax(dim=1)
        return (sequence * weights).sum(dim=1)


class DascoliMSNNWordClassifier(nn.Module):
    """Keep the proven MSNN temporal path and add parallel geometry/MHA spatial cues."""

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        embedding_dim: int,
        n_samples: int = 250,
        hidden: int = 160,
        mha_dim: int = 64,
        mha_heads: int = 4,
    ):
        super().__init__()
        if n_samples <= 0 or mha_dim % mha_heads:
            raise ValueError("n_samples must be positive and mha_dim divisible by heads.")

        self.spatial = SpatialFilter(n_channels, hidden)

        self.geometry_merger = ChannelMerger(
            chout=270,
            pos_dim=512,
            n_subjects=1,
            per_subject=True,
        )
        self.geometry_projection = nn.Sequential(
            nn.Conv1d(270, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.geometry_branch_weight = 0.1

        self.channel_projection = nn.Conv1d(n_channels, 270, kernel_size=1)
        self.channel_mha_in = nn.Linear(n_samples, mha_dim)
        self.channel_mha = nn.MultiheadAttention(
            embed_dim=mha_dim,
            num_heads=mha_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.channel_mha_out = nn.Linear(mha_dim, n_samples)
        self.mha_branch_weight = 0.1

        self.temporal = nn.Sequential(
            DilatedResidualBlock(hidden, dilation=1, dropout=0.15),
            DilatedResidualBlock(hidden, dilation=2, dropout=0.15),
            DilatedResidualBlock(hidden, dilation=4, dropout=0.2),
            DilatedResidualBlock(hidden, dilation=8, dropout=0.25),
            DilatedResidualBlock(hidden, dilation=16, dropout=0.3),
            DilatedResidualBlock(hidden, dilation=32, dropout=0.3),
        )
        self.pool = AttentionPool1d(hidden)
        self.trunk_dropout = nn.Dropout(0.3)
        self.embedding_head = nn.Linear(hidden, embedding_dim)
        self.class_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(
        self,
        meg: torch.Tensor,
        subject_ids: torch.Tensor,
        channel_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.spatial(meg)
        geometry = self.geometry_merger(meg, subject_ids, channel_positions)

        channel_tokens = self.channel_projection(meg)
        channel_tokens = self.channel_mha_in(channel_tokens)
        attended, _ = self.channel_mha(
            channel_tokens, channel_tokens, channel_tokens, need_weights=False
        )
        mha_branch = self.channel_mha_out(attended)
        geometry = geometry + self.mha_branch_weight * mha_branch

        x = spatial + self.geometry_branch_weight * self.geometry_projection(geometry)
        features = self.temporal(x)
        pooled = self.trunk_dropout(self.pool(features))
        return self.embedding_head(pooled), self.class_head(pooled)


class BatchSigLipLoss(nn.Module):
    """Multi-positive sigmoid loss over normalized T5 word targets."""

    def __init__(self, initial_scale: float = 10.0, initial_bias: float = -10.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(initial_scale).log())
        self.bias = nn.Parameter(torch.tensor(initial_bias))

    def forward(
        self,
        predictions: torch.Tensor,
        target_embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        predictions = F.normalize(predictions.float(), dim=1)
        targets = F.normalize(target_embeddings.float(), dim=1)
        scale = self.log_scale.float().clamp(max=4.6052).exp()
        logits = scale * (predictions @ targets.T) + self.bias.float()
        positive_pairs = labels[:, None].eq(labels[None, :]).to(logits.dtype)
        return F.binary_cross_entropy_with_logits(
            logits, positive_pairs, reduction="sum"
        ) / max(1, predictions.shape[0])
