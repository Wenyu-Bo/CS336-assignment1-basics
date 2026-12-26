import torch
import math
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.attention import MultiheadSelfAttention
from cs336_basics.positionwise_feedforward import SwiGLU

class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float,
        max_seq_len: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):

        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)

        self.attn = MultiheadSelfAttention(d_model=d_model, nums_heads=num_heads,
                                            theta=theta, max_seq_len=max_seq_len,
                                            device=device, dtype=dtype)
        
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[Tensor, " batch sequence_length d_model"]
    ) -> Float[Tensor, " batch sequence_length d_model"]:
    
        x_norm = self.ln1(x)
        mha = self.attn(x_norm)
        y = x + mha
        y_norm = self.ln2(y)
        return self.ffn(y_norm) + y
