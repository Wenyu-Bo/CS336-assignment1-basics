import torch


def data_loading(x, batch_size, context_length, device = torch.device):
    l = len(x)
    maximal = l - context_length
    start = torch.randint(0, maximal, (batch_size,))

    start = start.unsqueeze(-1)
    offset = torch.arange(context_length).unsqueeze(0)

    idx = start + offset

    sample = torch.tensor(x[idx]).to(device = device, dtype = torch.int64)
    target = torch.tensor(x[idx + 1]).to(device = device, dtype = torch.int64)

    return sample, target
    
