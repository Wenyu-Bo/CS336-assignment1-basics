import torch

def softmax(x: torch.Tensor, dimension: int):
    M = x.max(dim = dimension, keepdim = True).values
    EXP = torch.exp(x - M)

    return EXP / EXP.sum(dim = dimension, keepdim = True)