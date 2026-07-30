import math
from typing import Tuple

import torch
from torch import nn


def safe_softmax(x: torch.Tensor, mask=None, dim=-1, eps=1e-8):
    if mask is not None:
        all_masked = mask.all(dim=dim, keepdim=True)

        if all_masked.any():
            x = x.clone()
            idx0 = torch.zeros(
                x.shape[:dim] + x.shape[dim + 1 :], dtype=torch.long, device=x.device
            )
            x.scatter_(dim, idx0.unsqueeze(dim), 0.0)

    probs = nn.functional.softmax(x, dim=dim)

    return probs


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(
            1
        )  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # (max_len, d_model // 2)
        truncated_div_term = div_term[: d_model // 2]
        pe[:, 1::2] = torch.cos(position * truncated_div_term)  #
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0), :, :]

        return self.dropout(x)


class RoPE(nn.Module):
    def __init__(self, d: int, base: int = 10_000) -> None:
        super().__init__()
        self.base = base
        self.d = d
        self.cos_cached = None
        self.sin_cached = None

    def _build_cache(self, x: torch.Tensor):
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        seq_len = x.shape[0]
        theta = 1.0 / (self.base ** (torch.arange(0, self.d, 2).float() / self.d)).to(
            x.device
        )  # THETA = 10,000^(-2*i/d) or 1/10,000^(2i/d)
        seq_idx = (
            torch.arange(seq_len, device=x.device).float().to(x.device)
        )  # Position Index -> [0,1,2...seq-1]
        idx_theta = torch.einsum(
            "n,d->nd", seq_idx, theta
        )  # Calculates m*(THETA) = [ [0, 0...], [THETA_1, THETA_2...THETA_d/2], ... [seq-1*(THETA_1), seq-1*(THETA_2)...] ]
        idx_theta2 = torch.cat(
            [idx_theta, idx_theta], dim=1
        )  # [THETA_1, THETA_2...THETA_d/2] -> [THETA_1, THETA_2...THETA_d]
        self.cos_cached = idx_theta2.cos()[
            :, None, None, :
        ]  # Cache [cosTHETA_1, cosTHETA_2...cosTHETA_d]
        self.sin_cached = idx_theta2.sin()[
            :, None, None, :
        ]  # cache [sinTHETA_1, sinTHETA_2...sinTHETA_d]

    def _neg_half(self, x: torch.Tensor) -> torch.Tensor:
        d_2 = self.d // 2  #

        return torch.cat(
            [-x[:, :, :, d_2:], x[:, :, :, :d_2]], dim=-1
        )  # [x_1, x_2,...x_d] -> [-x_d/2, ... -x_d, x_1, ... x_d/2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._build_cache(x)
        neg_half_x = self._neg_half(x)
        x_rope = (x * self.cos_cached[: x.shape[0]]) + (
            neg_half_x * self.sin_cached[: x.shape[0]]
        )  # [x_1*cosTHETA_1 - x_d/2*sinTHETA_d/2, ....]

        return x_rope


class GatedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)
        self.pe_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (
            x
            + torch.clamp(torch.relu(self.pe_gate), max=1.0)
            * self.pe[: x.size(0), :, :]
        )
        return self.dropout(x)


class OrgAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=1, dropout=dropout, batch_first=True
        )
        self.attn_layer_norm = nn.LayerNorm(hidden_dim)  # ffn
        self.ffn = nn.Sequential(  # ffn
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self, query: torch.Tensor, keys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query.shape [b * s, 1, h]
        keys.shape [b * s, t, h]
        """
        attn_output, attn_weights = self.attn(query, keys, keys)
        attn_output_norm = self.attn_layer_norm(attn_output)  # fnn
        ffn_output = self.ffn(attn_output_norm)  # ffn

        # return attn_output, attn_weights
        return ffn_output, attn_weights


class HawkesAttention(nn.Module):
    def __init__(self, hidden_dim: int, attention_type="general") -> None:
        super().__init__()

        if attention_type not in ["dot", "general"]:
            raise ValueError("Invalid attention type selected.")

        self.attention_type = attention_type
        if self.attention_type == "general":
            self.linear_in = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.linear_out = torch.nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.softmax = torch.nn.Softmax(dim=-1)
        self.tanh = torch.nn.Tanh()
        self.ae = torch.nn.Parameter(torch.FloatTensor(1, 1, 1))
        self.ab = torch.nn.Parameter(torch.FloatTensor(1, 1, 1))

    def forward(self, query, context):
        """
        query.shape [b * s, 1, h]
        context.shape [b * s, t, h]
        """
        batch_size, output_len, dimensions = query.size()  # [b * s, 1, 64]
        query_len = context.size(1)  # [t]

        if self.attention_type == "general":
            query = query.reshape(batch_size * output_len, dimensions)
            query = self.linear_in(query)
            query = query.reshape(batch_size, output_len, dimensions)

        attention_scores = torch.bmm(
            query, context.transpose(1, 2).contiguous()
        )  # [b * s, 1, t]
        weights = self.softmax(attention_scores)  # [b * s, 1, t]
        delta_t = torch.arange(
            query_len - 1, -1, -1, device=context.device, dtype=context.dtype
        ).view(1, 1, query_len)  # [1, 1, t]
        bt = torch.exp(-self.ab * delta_t)  # [1, 1, t]

        term_2 = nn.functional.relu(self.ae * weights * bt)  # [b * s, 1, t]
        weights2 = weights + term_2  # [b * s, 1, t]
        mix = torch.bmm(weights2, context)  # [b * s, 1, h]
        combined = torch.cat((mix, query), dim=-1)  # [b * s, 1, 2h]
        output = self.linear_out(
            combined.reshape(batch_size * output_len, 2 * dimensions)
        ).reshape(batch_size, output_len, dimensions)  # [b * s, 1, h]
        output = self.tanh(output)

        return output, weights
