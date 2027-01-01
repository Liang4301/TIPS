import torch
from torch import nn

from .new_transformer import NewTransformer


class CSGateTransformer(NewTransformer):
    """`none` backbone + a per-day market-state gate on the hidden states.

    After the temporal encoder the per-stock hidden states H [b, s, h] are
    modulated by a gate produced from a day-level state vector (the
    cross-sectional mean and std of H). The last gate layer is
    zero-initialised, so training starts from the unmodified `none` backbone.

    state_mode selects which day's state is paired with today's stocks:
      "same"       : today's cross-sectional state (the proposal)
      "same_noise" : today's state + Gaussian noise during training only
      "rand"       : state of another day (derangement across the batch)
      "roll"       : previous day's state inside the batch (old placebo; confounded
                     by market-state autocorrelation)
      "const"      : state zeroed -> constant per-channel gate (capacity-only control)
    """

    MODES = ("same", "same_noise", "rand", "roll", "const")

    def __init__(
        self, state_mode: str = "same", state_noise: float = 0.5, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        h = self.hidden_dim
        if state_mode not in self.MODES:
            raise ValueError(f"unknown state_mode: {state_mode}")
        self.state_mode = state_mode
        self.state_noise = state_noise
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * h, h),
            nn.Tanh(),
            nn.Linear(h, h),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    @staticmethod
    def _derangement(b: int, device: torch.device) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(1234)
        perm = torch.randperm(b, generator=gen)
        if b > 1 and bool((perm == torch.arange(b)).any()):
            perm = torch.roll(perm, 1)
        return perm.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, s, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * s, t, f).permute(1, 0, 2)
        x = self.input_proj(x)
        mask = self._get_mask(t, b * s, x.device)
        attn_out = self.transformer_encoder(x, mask=mask)
        hidden = attn_out[-1].reshape(b, s, -1)  # [b, s, h]

        state = torch.cat(
            [hidden.mean(dim=1), hidden.std(dim=1, unbiased=False)], dim=-1
        )  # [b, 2h]

        if self.state_mode == "rand":
            if self.training:
                perm = torch.randperm(b, device=state.device)
            else:
                perm = self._derangement(b, state.device)
            state = state[perm]
        elif self.state_mode == "roll":
            state = torch.roll(state, shifts=1, dims=0)
        elif self.state_mode == "const":
            state = torch.zeros_like(state)
        elif self.state_mode == "same_noise" and self.training:
            scale = state.std(dim=0, keepdim=True).detach()
            state = state + self.state_noise * torch.randn_like(state) * scale

        gate = torch.tanh(self.gate_mlp(state))  # [b, h]
        hidden = hidden * (1.0 + gate.unsqueeze(1))

        final_out = self.fc_out(hidden)
        return final_out.squeeze(-1)
