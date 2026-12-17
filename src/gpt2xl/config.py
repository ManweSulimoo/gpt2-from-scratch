"""
config.py -- The hyperparameters of GPT-2, and the four sizes published by OpenAI.

    name          parameters   n_layer   n_head   n_embd
    gpt2             124 M        12        12       768
    gpt2-medium      355 M        24        16      1024
    gpt2-large       774 M        36        20      1280
    gpt2-xl         1558 M        48        25      1600

The four sizes share the tokenizer (50,257 tokens), the context (1024 tokens) and the dimension
of each attention head (n_embd / n_head = 64).
"""
from dataclasses import dataclass

PRESETS = {
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
    "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
    "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),
}


@dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters of a GPT-2 model; the defaults are those of GPT-2 small.

    Attributes:
        vocab_size (int): number of tokens. 50,257 is the GPT-2 tokenizer; 50,304, the next multiple of 128,
            makes the matrix products faster when training from scratch (the extra tokens are never seen).
        n_ctx (int): context length: the number of positions the model knows.
        n_layer (int): number of transformer blocks.
        n_head (int): number of attention heads; n_embd must be a multiple of it.
        n_embd (int): width of the model (d_model in the original Transformer).
        dropout (float): dropout probability. GPT-2 used 0.1; 0 is the usual choice for pretraining,
            where each token is seen only once and the model cannot overfit.
        bias (bool): biases in the linear layers and in the LayerNorms, as in GPT-2.
    """
    vocab_size: int = 50257
    n_ctx: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self):
        """Checks that the heads split n_embd evenly."""
        if self.n_embd % self.n_head:
            raise ValueError(f"n_embd = {self.n_embd} is not a multiple of n_head = {self.n_head}")

    @classmethod
    def from_preset(cls, name, **overrides):
        """Configuration of one of the published sizes.

        Args:
            name (str): "gpt2", "gpt2-medium", "gpt2-large" or "gpt2-xl" (the names used by Hugging Face).
            **overrides: fields to change, e.g. vocab_size=50304 or dropout=0.1.

        Returns:
            GPTConfig: the configuration.
        """
        return cls(**{**PRESETS[name], **overrides})
