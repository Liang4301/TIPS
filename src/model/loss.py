import torch
from torch import nn


def true_soft_rank(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True, unbiased=False)
    std = torch.clamp(std, min=1e-6)
    return torch.sigmoid(1.83 * (x - mean) / (2 * std + 1e-8))


class SpearmanCorr(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_rank = true_soft_rank(pred)
        target_rank = true_soft_rank(target)
        pred_rank_demean = pred_rank - pred_rank.mean(dim=-1, keepdim=True)
        target_rank_demean = target_rank - target_rank.mean(dim=-1, keepdim=True)
        pred_rank_norm = pred_rank_demean / (
            pred_rank_demean.norm(dim=-1, keepdim=True) + 1e-8
        )
        target_rank_norm = target_rank_demean / (
            target_rank_demean.norm(dim=-1, keepdim=True) + 1e-8
        )
        corr = (pred_rank_norm * target_rank_norm).sum(dim=-1)
        return corr
