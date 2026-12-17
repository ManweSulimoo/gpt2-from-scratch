"""
model.py -- GPT-2: a decoder-only transformer that predicts the next token (Radford et al. 2019).

    token ids (B, T)
      -> token embedding + position embedding                       (B, T, n_embd)
      -> n_layer x Block:  x = x + attn(ln_1(x))                    pre-norm: each sub-block reads a normalised
                           x = x + mlp(ln_2(x))                      copy of x and adds its output to x
      -> final LayerNorm -> output layer                            (B, T, vocab_size): scores of the next token

    B: number of sequences in the batch, T: number of tokens per sequence, n_embd: width of the model.

The computation is exactly that of GPT-2; the implementation is written for speed:
  * Q, K and V come from a single linear layer: one matrix product instead of three;
  * the attention is F.scaled_dot_product_attention with is_causal=True: PyTorch uses its fastest kernel
    (FlashAttention on NVIDIA GPUs) and never stores the (T, T) matrix of attention weights;
  * the output layer shares its weights with the token embedding (weight tying);
  * optional gradient checkpointing, to fit the large sizes in memory during training;
  * an optional KV cache (generation.py), so that generation computes only the new tokens.
The modules are named as in GPT-2 (transformer.h.0.attn.c_attn, ...), so that the weights published
by OpenAI can be loaded as they are.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention, causal: each token looks at itself and at the tokens before it."""

    def __init__(self, config, layer):
        """Builds the layers.

        Args:
            config (GPTConfig): hyperparameters.
            layer (int): index of the block (0 to n_layer - 1), where this layer keeps its keys and values
                in a KV cache.
        """
        super().__init__()
        self.n_head = config.n_head
        self.layer = layer
        self.dropout = config.dropout
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)   # Q, K and V at once
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)       # mixes the heads
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, cache=None):
        """Attention output (B, T, n_embd) of the input x (B, T, n_embd).

        With a KV cache (generation), x holds only the new tokens: their keys and values join those of
        the tokens before them in the cache, and their queries look at all of them.
        """
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)                            # 3 x (B, T, C)
        # Each head works in its own subspace of C / n_head dimensions; moving the heads before T
        # makes them a batch dimension, computed in parallel: (B, T, C) -> (B, n_head, T, C / n_head)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if cache is None:
            # softmax(Q K^T / sqrt(C / n_head) + causal mask) V, by the fastest kernel available
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)
        else:
            k, v = cache.update(self.layer, k, v)                           # (B, n_head, L, C / n_head)
            L = k.shape[2]                                                  # positions so far, new ones included
            # The T new queries are the LAST T of the L positions: query i may see the keys 0 .. L - T + i.
            # (is_causal=True would align the mask on the first keys, which is only right when T == L.)
            mask = torch.ones(T, L, dtype=torch.bool, device=x.device).tril(diagonal=L - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, C)                              # heads side by side again
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Feed-forward network, applied to each token separately: n_embd -> 4 n_embd -> GELU -> n_embd."""

    def __init__(self, config):
        """Builds the layers.

        Args:
            config (GPTConfig): hyperparameters.
        """
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")                # the approximation used by OpenAI
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """MLP output (B, T, n_embd) of the input x (B, T, n_embd)."""
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Transformer block: attention (the tokens exchange information), then MLP (each token is
    processed alone). Pre-norm: each sub-block reads a normalised copy of x and adds its output to x."""

    def __init__(self, config, layer):
        """Builds the layers.

        Args:
            config (GPTConfig): hyperparameters.
            layer (int): index of the block in the stack (0 to n_layer - 1).
        """
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config, layer)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, cache=None):
        """Block output (B, T, n_embd) of the input x (B, T, n_embd); cache: see CausalSelfAttention."""
        x = x + self.attn(self.ln_1(x), cache)
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    """GPT-2 language model.

    Attributes:
        config (GPTConfig): hyperparameters.
        transformer (nn.ModuleDict): wte (token embedding), wpe (position embedding), drop (dropout),
            h (the n_layer blocks) and ln_f (final LayerNorm).
        lm_head (nn.Linear): output layer; its weight is that of wte (weight tying).
        gradient_checkpointing (bool): during training, recompute the activations of each block in the
            backward pass instead of storing them: much less memory, about a third more computation.
    """

    def __init__(self, config):
        """Builds the model and initialises its weights as in GPT-2.

        Args:
            config (GPTConfig): hyperparameters.
        """
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.n_ctx, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config, layer) for layer in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight      # weight tying: one matrix to read and write tokens
        self.gradient_checkpointing = False

        self.apply(self._init_weights)
        # Each block adds two outputs (attention and MLP) to the residual stream x. Their last layers
        # start 1 / sqrt(2 n_layer) smaller, so that the variance of x does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        """GPT-2 initialisation: weights ~ N(0, 0.02), biases at 0 (the LayerNorms keep 1 and 0)."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, tokens, targets=None, cache=None):
        """Scores (logits) of the next token at each position, and the loss if the targets are given.

        Args:
            tokens (torch.Tensor): token ids, shape (B, T): the whole sequences (T <= n_ctx), or, with a
                cache, only the tokens that follow those already in it.
            targets (torch.Tensor or None): the token that follows each position, shape (B, T);
                -1 marks a position to leave out of the loss. Not used with a cache.
            cache (KVCache or None): keys and values of the tokens already processed (generation.py).

        Returns:
            tuple: (logits, loss): logits (B, T, vocab_size), or (B, 1, vocab_size) with a cache, since
            generation needs only the last position; loss, the mean cross-entropy (scalar tensor), or None
            without targets.
        """
        T = tokens.shape[1]
        start = 0 if cache is None else cache.length                    # position of the first token
        if start + T > self.config.n_ctx:
            raise ValueError(f"{start + T} tokens, but the context of the model is {self.config.n_ctx}")
        pos = torch.arange(start, start + T, device=tokens.device)
        x = self.transformer.drop(self.transformer.wte(tokens) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x, cache)
        if cache is not None:
            cache.length += T
            x = x[:, -1:]                       # generation needs only the scores of the last position
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
        return logits, loss

    def num_params(self):
        """Number of parameters; the output layer, shared with wte, is counted once."""
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_pretrained(cls, name):
        """GPT-2 with the weights published by OpenAI, downloaded from the Hugging Face Hub (then cached).

        The checkpoint names its tensors as this module does, without the "transformer." prefix, with
        two differences: its linear layers ("Conv1D") store their weight transposed, and each block
        also holds its causal mask (attn.bias), which is not a weight. The output layer is tied to wte,
        so the file does not contain it.

        Args:
            name (str): "gpt2", "gpt2-medium", "gpt2-large" or "gpt2-xl".

        Returns:
            GPT: the model with OpenAI's weights, in evaluation mode.
        """
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        model = cls(GPTConfig.from_preset(name))
        theirs = load_file(hf_hub_download(f"openai-community/{name}", "model.safetensors"))
        ours = model.state_dict()
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        loaded = set()
        with torch.no_grad():
            for key, value in theirs.items():
                if key.endswith(".attn.bias"):                  # the causal mask, not a weight
                    continue
                ours["transformer." + key].copy_(value.t() if key.endswith(transposed) else value)
                loaded.add("transformer." + key)
        missing = set(ours) - loaded - {"lm_head.weight"}      # lm_head is wte
        if missing:
            raise RuntimeError(f"weights missing from the checkpoint: {sorted(missing)}")
        return model.eval()
