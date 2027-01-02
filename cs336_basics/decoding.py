from cs336_basics.softmax import softmax
import torch

def decoding(model, input, eos_token_id, max_len = None, temperature = 1, topp = None):
    result = input.new_empty((1, 0))
    model.eval()

    while True:
        if input.shape[1] > model.context_length:
            input = input[:, -model.context_length:]

        with torch.no_grad():
            logit = model(input)[:,-1,:]
        prob = softmax(logit/temperature, -1)

        if topp is not None:
            sorted_probs, sorted_indices = torch.sort(prob, dim = -1, descending = True)
            cumulative_probs = torch.cumsum(sorted_probs, dim = -1)

            masked = (cumulative_probs - sorted_probs) >= topp
            idx = torch.multinomial(sorted_probs.masked_fill(masked, 0.0), num_samples = 1)

            token = torch.gather(sorted_indices, -1, idx)
        else:
            token = torch.multinomial(prob, num_samples = 1)

        if token == eos_token_id:
            return result

        result = torch.cat([result, token], dim = 1)
        input = torch.cat([input, token], dim = 1)

        if max_len is not None and result.shape[1] >= max_len:
            return result



