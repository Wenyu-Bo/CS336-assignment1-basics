import torch
import math
from einops import einsum
from torch import nn
from cs336_basics.linear import Linear
from jaxtyping import Bool, Float, Int
from torch import Tensor

class SwiGLU(torch.nn.Module):
    def __init__(
        self, 
        d_model: int, 
        d_ff: int, 
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None
    ):

        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device = device, dtype = dtype)
        self.w2 = Linear(d_ff, d_model, device = device, dtype = dtype)
        self.w3 = Linear(d_model, d_ff, device = device, dtype = dtype)
        
    def forward(
        self,
        x: Float[Tensor, " ... d_model"]
    ) -> Float[Tensor, " ... d_model"]:
    
        gate = self.w1(x)
        value = self.w3(x)
        hidden = gate * torch.sigmoid(gate) * value

        return self.w2(hidden)