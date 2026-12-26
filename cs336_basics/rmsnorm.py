import torch
import math
from einops import einsum
from torch import nn

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(d_model, device = device, dtype = dtype)
        )
        self.dim = d_model
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(torch.pow(x, 2), dim = -1, keepdim = True)+ self.eps)
        x = x / rms * self.weight
        return x.to(in_dtype)


