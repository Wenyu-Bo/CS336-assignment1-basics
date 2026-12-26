import torch
import math
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor
from cs336_basics.softmax import softmax
from cs336_basics.rope import RotaryPositionalEmbedding
from cs336_basics.linear import Linear

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:

    d_k = K.shape[-1]
    inside = einsum(Q, K, "... n d_k, ... m d_k -> ... n m") / math.sqrt(d_k)

    if mask is not None:
        inside.masked_fill_(~mask, -torch.inf)
        # inside = torch.where(mask, inside, -torch.inf)

    S = softmax(inside, dimension = -1)
    return einsum(S, V, "... n m, ... m d_v -> ... n d_v")

class MultiheadSelfAttention(torch.nn.Module):
    def __init__(
        self, 
        d_model: int, 
        nums_heads: int, 
        theta: float = None, 
        max_seq_len: int = None, 
        device: torch.device | None = None, 
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.d_k = self.d_v = d_model // nums_heads

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        if theta and max_seq_len:
            self.rope = RotaryPositionalEmbedding(theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device)
        else:
            self.rope = None


    def forward(
        self,
        x: Float[Tensor, " ... sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None
    ) -> Float[Tensor, " ... sequence_length d_model"]:
    
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q = rearrange(Q, "... seq_len (h d_k) -> ... h seq_len d_k", d_k = self.d_k)
        K = rearrange(K, "... seq_len (h d_k) -> ... h seq_len d_k", d_k = self.d_k)
        V = rearrange(V, "... seq_len (h d_v) -> ... h seq_len d_v", d_v = self.d_v)

        seq_len = x.shape[-2]

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device = x.device)
            token_positions = token_positions.unsqueeze(-2)

            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        mask = torch.ones((seq_len, seq_len), dtype = torch.bool, device = x.device)
        mask = torch.tril(mask)

        Attention = scaled_dot_product_attention(Q, K, V, mask)

        Attention = rearrange(Attention, "... h seq_len d_v -> ... seq_len (h d_v)")

        return self.output_proj(Attention)
