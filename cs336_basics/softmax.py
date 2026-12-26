import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

def softmax(
    x: Float[Tensor, " ..."],
    dimension: int
) -> Float[Tensor, " ..."]:

    M = x.max(dim = dimension, keepdim = True).values
    EXP = torch.exp(x - M)

    return EXP / EXP.sum(dim = dimension, keepdim = True)