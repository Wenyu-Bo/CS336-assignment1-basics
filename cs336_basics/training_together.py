import argparse
import torch
import numpy as np
from cs336_basics import *

def parse_args():
    parser = argparse.ArgumentParser(description="Train TransformerLM")

    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=352)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--warmup_iters", type=int, default=100)
    parser.add_argument("--cosine_cycle_iters", type=int, default=2000)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_iters", type=int, default=2000)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--checkpoint_path", type=str, default="ckpt.pt")
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()

def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr

@torch.no_grad()
def estimate_loss(model, train_data, val_data, args):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(args.eval_iters, device=args.device)
        for k in range(args.eval_iters):
            x, y = data_loading(data, args.batch_size, args.context_length, args.device)
            logits = model(x)
            loss = cross_entropy(logits, y)
            losses[k] = loss
        out[split] = losses.mean().item()
    model.train()
    return out

def train(args):
    device = torch.device(args.device)
    train_data = np.load(args.train_path, mmap_mode="r")
    val_data = np.load(args.val_path, mmap_mode="r")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    start_iter = 0
    if args.resume:
        start_iter = load_checkpoint(args.checkpoint_path, model, optimizer)

    model.train()
    for it in range(start_iter, args.max_iters):
        lr = learning_rate_schedule(
            it, args.max_lr, args.min_lr, args.warmup_iters, args.cosine_cycle_iters
        )
        set_lr(optimizer, lr)

        x, y = data_loading(train_data, args.batch_size, args.context_length, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = cross_entropy(logits, y)
        loss.backward()

        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()

        if (it + 1) % args.log_interval == 0:
            print(f"Step {it+1} | Train Loss {loss.item():.3f} | LR {lr:.6f}")

        if (it + 1) % args.eval_interval == 0:
            metrics = estimate_loss(model, train_data, val_data, args)
            print(
                f"Step {it+1} | Train Loss {metrics['train']:.3f} "
                f"| Val Loss {metrics['val']:.3f} | LR {lr:.6f}"
            )

        if (it + 1) % args.save_interval == 0 or (it + 1) == args.max_iters:
            save_checkpoint(model, optimizer, it + 1, args.checkpoint_path)


if __name__ == "__main__":
    args = parse_args()
    train(args)