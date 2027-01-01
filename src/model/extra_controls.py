import torch
from torch import nn

from .new_transformer import NewTransformer


class _ExtraHeadTransformer(NewTransformer):
    """`none` backbone with one small extra operation on the last hidden states."""

    def _hidden(self, x: torch.Tensor) -> torch.Tensor:
        b, t, s, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * s, t, f).permute(1, 0, 2)
        x = self.input_proj(x)
        mask = self._get_mask(t, b * s, x.device)
        attn_out = self.transformer_encoder(x, mask=mask)
        return attn_out[-1].reshape(b, s, -1)  # [b, s, h]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self._modify(self._hidden(x))
        return self.fc_out(hidden).squeeze(-1)


class ScaleOnlyTransformer(_ExtraHeadTransformer):
    """Learnable per-channel multiplicative scale (init 1), no MLP, no state."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scale = nn.Parameter(torch.ones(self.hidden_dim))

    def _modify(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.scale


class BiasOnlyTransformer(_ExtraHeadTransformer):
    """Learnable per-channel additive bias (init 0), no MLP, no state."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.bias = nn.Parameter(torch.zeros(self.hidden_dim))

    def _modify(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.bias


class ResMLPTransformer(_ExtraHeadTransformer):
    """Zero-init residual MLP on the hidden states (params ~= gate_mlp, no state)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        h = self.hidden_dim
        mid = (3 * h) // 2
        self.res_mlp = nn.Sequential(
            nn.Linear(h, mid),
            nn.GELU(),
            nn.Linear(mid, h),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def _modify(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.res_mlp(hidden)
