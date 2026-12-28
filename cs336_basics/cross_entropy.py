import torch
import math
from torch import nn
from jaxtyping import Bool, Float, Int
from torch import Tensor

def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:

    M = inputs.max(dim = -1, keepdim = True).values
    inputs = inputs - M
    denum = torch.exp(inputs).sum(dim = -1, keepdim = True)

    return (-torch.gather(inputs, -1, targets.unsqueeze(dim = -1)) + torch.log(denum)).mean()