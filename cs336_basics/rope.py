import torch
import math
from einops import einsum
from torch import nn
from jaxtyping import Bool, Float, Int
from torch import Tensor

class  RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(
        self, 
        theta: float, 
        d_k: int, 
        max_seq_len: int, 
        device: torch.device | None = None
    ):

        super().__init__()

        i = torch.arange(max_seq_len, device = device)
        k = torch.arange(1, d_k//2 + 1, device = device)

        denum_part = torch.pow(theta, -(2 * k-2) / d_k)
        theta_i_k = torch.outer(i, denum_part)

        self.register_buffer("cos", theta_i_k.cos(), persistent = False)
        self.register_buffer("sin", theta_i_k.sin(), persistent = False)

    def forward(
        self, 
        x: Float[Tensor, " ... sequence_length d_k"],
        token_positions: Int[Tensor, " ... sequence_length"]
    ) -> Float[Tensor, " ... sequence_length d_k"]:

        COS = self.cos[token_positions]
        SIN = self.sin[token_positions]

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        result = torch.empty_like(x)
        result[..., 0::2] = COS * x1 - SIN * x2
        result[..., 1::2] = SIN * x1 + COS * x2
        return result