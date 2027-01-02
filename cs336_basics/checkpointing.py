import torch

def save_checkpoint(model, optimizer, iteration, out):
    dictionary = {
        "model": model.state_dict(),
        "opt": optimizer.state_dict(),
        "iter": iteration
    }
    torch.save(dictionary, out)


def load_checkpoint(src, model, optimizer):
    dictionary = torch.load(src)
    model.load_state_dict(dictionary["model"])
    optimizer.load_state_dict(dictionary["opt"])
    return dictionary["iter"]