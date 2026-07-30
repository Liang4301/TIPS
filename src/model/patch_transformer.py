import torch
from torch import nn

from .model_utils import PositionalEncoding


class PatchTransformer(nn.Module):
    def __init__(
        self,
        patch_len: int,
        seq_len: int,
        stride: int,
        n_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (seq_len - patch_len) // stride + 1
        self.input_dim = patch_len * n_features
        self.patch_embedding = nn.Linear(self.input_dim, d_model)
        self.pe = PositionalEncoding(d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="relu",
            batch_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers=n_layers
        )
        self.fc_out = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, s, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * s, t, f)  # [b * s, t, f]
        x_patched = x.unfold(
            dimension=1, size=self.patch_len, step=self.stride
        )  # [b * s, num_patches, f, patch_len]
        x_patched = x_patched.permute(0, 1, 3, 2)  # [b * s, num_patches, patch_len, f]
        x_flattened = x_patched.reshape(
            b * s, self.num_patches, -1
        )  # [b * s, num_patches, patch_len * f]
        enc_out = self.patch_embedding(x_flattened)  # [b * s, num_patches, d_model]
        enc_out = enc_out.permute(1, 0, 2)  # [num_patches, b * s, d_model]
        enc_out = self.layer_norm(self.pe(enc_out))  # [num_patches, b * s, d_model]
        transformer_out = self.transformer_encoder(
            enc_out
        )  # [num_patches, b * s, d_model]
        flat_out = transformer_out[-1].reshape(b, s, -1)  # [b, s, d_model]
        final_out = self.fc_out(flat_out).squeeze(-1)  # [b, s]

        return final_out
