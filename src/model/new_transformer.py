import math
from typing import Optional

import torch
from torch import nn

from .model_utils import PositionalEncoding


class NewTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        mask_type: str,
    ) -> None:
        super().__init__()
        self.mask_type = mask_type
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            PositionalEncoding(hidden_dim, dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers=num_layers
        )
        self.rpb_num_buckets = 32
        self.rpb_max_distance = 128
        self.rpb_bidirectional = True
        self.rpb_embedding = nn.Embedding(self.rpb_num_buckets, num_heads)

        closest_power_of_2 = 2 ** int(math.log2(num_heads))
        base_slopes = torch.pow(
            2,
            -torch.arange(1, closest_power_of_2 + 1, dtype=torch.float32)
            * 8
            / closest_power_of_2,
        )

        if closest_power_of_2 != num_heads:
            extra_slopes = torch.pow(
                2,
                -torch.arange(
                    1,
                    2 * (num_heads - closest_power_of_2) + 1,
                    2,
                    dtype=torch.float32,
                )
                * 8
                / closest_power_of_2,
            )
            base_slopes = torch.cat([base_slopes, extra_slopes])

        self.register_buffer("slopes", base_slopes.view(-1, 1, 1))  # [n_heads, 1, 1]

        self.mask_mapper = {
            "none": self._generate_none_mask,
            "causal_past": self._generate_causal_past_mask,
            "causal_future": self._generate_causal_future_mask,
            "alibi": self._generate_alibi_mask,
            "causal_alibi": self._generate_causal_alibi_mask,
            "penguin": self._generate_penguin_mask,
            "causal_penguin": self._generate_causal_penguin_mask,
            "rpb": self._generate_rpb_bias,
            "causal_rpb": self._generate_causal_rpb_bias,
        }
        self.mask_fn = self.mask_mapper[mask_type]
        self.needs_batch_expansion = mask_type in {
            "alibi",
            "causal_alibi",
            "penguin",
            "causal_penguin",
            "rpb",
            "causal_rpb",
        }

    def _generate_none_mask(
        self, seq_len: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """No mask."""
        mask = torch.zeros((seq_len, seq_len), device=device)

        return mask

    def _generate_causal_past_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """Generate causal attention mask."""
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"), diagonal=1
        )

        return mask

    def _generate_causal_future_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """Generate reverse causal attention mask."""
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"), diagonal=1
        ).permute(1, 0)

        return mask

    def _generate_alibi_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Creates a mask that is Relative (ALiBi).
        Returns: [Num_Heads, Seq_Len, Seq_Len]
        """
        context_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        memory_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        distance = torch.abs(context_pos - memory_pos)
        alibi_bias = distance * -1.0 * self.slopes

        return alibi_bias

    def _generate_causal_alibi_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """
        Creates a causal mask with ALiBi bias.
        Returns: [Num_Heads, Seq_Len, Seq_Len]
        """
        alibi_bias = self._generate_alibi_mask(seq_len, device)  # [num_heads, s, s]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        calibi_bias = alibi_bias.masked_fill_(causal_mask, float("-inf"))

        return calibi_bias

    def _generate_penguin_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """
        Creates penguin mask arXiv preprint arXiv:2508.13773 (2025).
        Periods: [2, 5, 10, 20]
        """
        periods = torch.tensor([2, 5, 10, 20])
        context_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        memory_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        distance = torch.abs(context_pos - memory_pos)  # [s, s]
        num_heads = self.slopes.shape[0]
        num_periods = periods.shape[0]

        head_periods = periods.repeat_interleave(num_heads // num_periods).to(device)

        if head_periods.shape[0] < num_heads:
            remainder = periods[: num_heads - head_periods.shape[0]]
            head_periods = torch.cat([head_periods, remainder])

        head_periods = head_periods.view(-1, 1, 1)  # [num_heads, 1, 1]
        u = distance % head_periods
        half_p = head_periods / 2
        b_hat = torch.where(u < half_p, u.float(), head_periods - u.float())
        periodic_bias = -1.0 * self.slopes * b_hat  # [num_heads, s, s]

        return periodic_bias

    def _generate_causal_penguin_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """
        Creates a causal mask with Penguin bias.
        Returns: [Num_Heads, Seq_Len, Seq_Len]
        """
        penguin_bias = self._generate_penguin_mask(seq_len, device)  # [num_heads, s, s]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        cpenguin_bias = penguin_bias.masked_fill_(causal_mask, float("-inf"))

        return cpenguin_bias

    def _relative_position_bucket(
        self, relative_position: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute bucket indices for relative positions.
        relative_position: [seq_len, seq_len] = k - q
        returns bucket ids in [0, num_buckets-1]
        """
        num_buckets = self.rpb_num_buckets
        max_distance = self.rpb_max_distance

        ret = torch.zeros_like(relative_position, dtype=torch.long)
        n = -relative_position  # want smaller buckets for n > 0 (keys before queries)

        if self.rpb_bidirectional:
            half = num_buckets // 2
            ret += (n < 0).long() * half
            n = n.abs()
            num_buckets = half  # remaining buckets for non-negative distances
        else:
            n = torch.clamp(n, min=0)

        # Now n >= 0
        max_exact = num_buckets // 2
        is_small = n < max_exact
        # Avoid log(0) and division by zero
        denom = max(1.0, math.log(max(max_distance, max_exact + 1) / max(1, max_exact)))
        val_if_large = (
            max_exact
            + (
                (torch.log(n.float() / max(1, max_exact) + 1e-6) / denom)
                * (num_buckets - max_exact)
            ).long()
        )
        val_if_large = torch.clamp(val_if_large, max=num_buckets - 1)

        ret += torch.where(is_small, n.long(), val_if_large)
        return torch.clamp(ret, min=0, max=num_buckets - 1)

    def _generate_rpb_bias(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate Relative Position Bias (learnable).
        Returns: [Num_Heads, Seq_Len, Seq_Len]
        """
        assert self.rpb_embedding is not None, (
            "RPB embedding should be initialized for rpb mask_type"
        )
        qpos = torch.arange(seq_len, device=device)[:, None]
        kpos = torch.arange(seq_len, device=device)[None, :]
        buckets = self._relative_position_bucket(kpos - qpos)  # [seq_len, seq_len]
        bias = self.rpb_embedding(buckets)  # [seq_len, seq_len, num_heads]

        return bias.permute(2, 0, 1)  # [num_heads, seq_len, seq_len]

    def _generate_causal_rpb_bias(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        rpb_bias = self._generate_rpb_bias(seq_len, device)  # [num_heads, s, s]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        crpb_bias = rpb_bias.masked_fill_(causal_mask, float("-inf"))

        return crpb_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [b, t, s, f]
        mask: Optional[torch.Tensor] - if provided, will be used directly;
            otherwise will be generated based on mask_type
        """
        b, t, s, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * s, t, f).permute(1, 0, 2)  # [t, b * s, f]
        x = self.input_proj(x)  # [t, b * s, h]
        mask = self._get_mask(t, b * s, x.device)
        attn_out = self.transformer_encoder(x, mask=mask)  # [t, b * s, h]
        attn_out = attn_out[-1].reshape(b, s, -1)  # [b, s, h]
        final_out = self.fc_out(attn_out)  # [b, s, 1]
        final_out = final_out.squeeze(-1)  # [b, s]

        return final_out

    def _get_mask(
        self, seq_len: int, batch_size: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Generate and expand mask based on pre-initialized mask function."""
        mask = self.mask_fn(seq_len, device)
        return (
            mask.repeat(batch_size, 1, 1)
            if (mask is not None and self.needs_batch_expansion)
            else mask
        )
