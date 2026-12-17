"""
generation.py -- Writing text with the model, one token at a time.

    prompt (B, T) -> one forward pass over the whole prompt, which fills the KV cache
                  -> then at each step: scores of the last position -> one token drawn -> fed back alone

  * KV cache: thanks to the causal mask, the keys and values of a token never change once computed.
    They are kept for every block, so each step computes only the new token instead of the whole sequence;
  * sampling: the temperature divides the scores (below 1: safer choices, above 1: more varied ones);
    top-k keeps the k most likely tokens; top-p keeps the most likely tokens until their probabilities
    add up to p. Temperature 0 always takes the most likely token (greedy).
"""
import torch


class KVCache:
    """Keys and values of the tokens already processed, for every block.

    The tensors are allocated once for the whole context at the first update, with the dtype and device of
    the keys: writing into them costs nothing, whereas growing them by concatenation would copy the whole
    cache at every step.

    Attributes:
        n_layer (int): number of blocks.
        n_ctx (int): context length, the number of positions the cache can hold.
        k (torch.Tensor or None): keys, shape (n_layer, B, n_head, n_ctx, head_dim); None until the first update.
        v (torch.Tensor or None): values, same shape.
        length (int): number of positions already stored; the model advances it after each forward pass.
    """

    def __init__(self, config):
        """Creates an empty cache.

        Args:
            config (GPTConfig): hyperparameters of the model.
        """
        self.n_layer, self.n_ctx = config.n_layer, config.n_ctx
        self.k = self.v = None
        self.length = 0

    def update(self, layer, k, v):
        """Stores the keys and values of T new positions for one block.

        Args:
            layer (int): index of the block.
            k (torch.Tensor): keys of the new positions, shape (B, n_head, T, head_dim).
            v (torch.Tensor): values of the new positions, same shape.

        Returns:
            tuple: (keys, values) of all the positions stored so far, shape (B, n_head, length + T, head_dim).
        """
        if self.k is None:
            shape = (self.n_layer, *k.shape[:2], self.n_ctx, k.shape[3])
            self.k, self.v = k.new_zeros(shape), v.new_zeros(shape)
        end = self.length + k.shape[2]
        self.k[layer, :, :, self.length:end] = k
        self.v[layer, :, :, self.length:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]


def sample(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Draws the next token from its scores.

    Args:
        logits (torch.Tensor): scores of the next token, shape (B, vocab_size).
        temperature (float): the scores are divided by it; 0 takes the most likely token (greedy).
        top_k (int or None): draw only among the k most likely tokens.
        top_p (float or None): draw only among the most likely tokens whose probabilities add up to top_p
            (nucleus sampling); the most likely token is always kept.
        generator (torch.Generator or None): random generator, on the device of logits, for reproducible draws.

    Returns:
        torch.Tensor: the tokens drawn, shape (B, 1).
    """
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits.float() / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]     # the k-th largest score
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        drop = probs.cumsum(dim=-1) - probs >= top_p      # the tokens more likely than this one reach top_p
        logits = logits.masked_fill(torch.zeros_like(drop).scatter(1, order, drop), float("-inf"))
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1, generator=generator)


@torch.no_grad()
def generate(model, tokens, max_new_tokens, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Continues each prompt with max_new_tokens tokens.

    The prompts go through the model once, which fills the KV cache; each step then feeds only the token
    just drawn.

    Args:
        model (GPT): the model; it is switched to evaluation mode during the generation, then restored.
        tokens (torch.Tensor): the prompts, token ids of shape (B, T), all of the same length.
        max_new_tokens (int): number of tokens to add; T + max_new_tokens must not exceed n_ctx.
        temperature (float): see sample; 0 = greedy.
        top_k (int or None): see sample.
        top_p (float or None): see sample.
        generator (torch.Generator or None): random generator, on the device of the model.

    Returns:
        torch.Tensor: the prompts followed by the new tokens, shape (B, T + max_new_tokens).
    """
    if tokens.shape[1] + max_new_tokens > model.config.n_ctx:
        raise ValueError(f"{tokens.shape[1]} + {max_new_tokens} tokens exceed the context of {model.config.n_ctx}")
    was_training = model.training
    model.eval()
    cache = KVCache(model.config)
    new, x = [], tokens
    for _ in range(max_new_tokens):
        logits = model(x, cache=cache)[0][:, -1]          # (B, vocab_size): scores of the next token
        x = sample(logits, temperature, top_k, top_p, generator)
        new.append(x)
    model.train(was_training)
    return torch.cat([tokens, *new], dim=1)
