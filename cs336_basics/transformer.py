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

from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear

class TransformerLM(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = torch.nn.ModuleList()

        for _ in range(num_layers):
            self.layers.append(
                TransformerBlock(d_model=d_model,num_heads=num_heads, d_ff=d_ff, 
                                theta=rope_theta, max_seq_len=context_length,
                                device=device, dtype=dtype)
                )
        
        self.ln_final = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)


    def forward(
        self,
        x: Int[Tensor, " batch_size sequence_length"]
    ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)

        x = self.ln_final(x)
        return self.lm_head(x) 