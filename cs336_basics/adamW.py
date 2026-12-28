from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, betas, eps):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 1)
                grad = p.grad.data

                alpha_t = lr * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)
                p.data -= lr * weight_decay * p.data

                m = state.get("m", torch.zeros_like(p.data))
                m = betas[0] * m + (1 - betas[0]) * grad

                v = state.get("v", torch.zeros_like(p.data))
                v = betas[1] * v + (1 - betas[1]) * grad ** 2
                
                p.data -= alpha_t * m / (torch.sqrt(v) + eps)

                state["m"] = m
                state["v"] = v
                state["t"] = t + 1
        return loss

def learning_rate_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        return min_learning_rate + (
            0.5 * (1 + math.cos((it - warmup_iters)/(cosine_cycle_iters - warmup_iters) * math.pi))
            * (max_learning_rate - min_learning_rate)
            )
    else:
        return min_learning_rate


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter], 
    max_l2_norm: float
):
    N = 0
    params = list(parameters)
    for p in params:
        if p.grad is None:
            continue
        grad = p.grad.data
        N += grad.norm() ** 2

    N = N ** 0.5

    if N > max_l2_norm:
        for p in params:
            if p.grad is None:
                continue
            grad = p.grad.data
            p.grad.data = grad * max_l2_norm / (N + 1e-6)
