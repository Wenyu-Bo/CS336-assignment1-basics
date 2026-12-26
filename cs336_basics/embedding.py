import torch
import math
from einops import einsum
from torch import nn

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device = device, dtype = dtype)
        )

        torch.nn.init.trunc_normal_(
            self.weight, mean = 0.0, std = 1.0, a = -3, b = 3
        )
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids.long()]