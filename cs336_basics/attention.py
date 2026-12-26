import torch
import math
from einops import einsum
from cs336_basics.softmax import softmax

def attention(Q, K, V, mask = None):
    d_k = K.shape[-1]
    inside = einsum(Q, K, "... n d_k, ... m d_k -> ... n m") / math.sqrt(d_k)

    if mask is not None:
        inside.masked_fill_(~mask, -torch.inf)
        # inside = torch.where(mask, inside, -torch.inf)

    S = softmax(inside, dimension = -1)
    return einsum(S, V, "... n m, ... m d_v -> ... n d_v")
