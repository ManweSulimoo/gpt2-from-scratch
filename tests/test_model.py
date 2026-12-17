"""
Tests of the model (pytest). Each one checks the code against an independent reference:
  * size: as many parameters as the Hugging Face GPT-2, for the four sizes;
  * causality: changing a token never changes the predictions at the positions before it;
  * gradient checkpointing: the same loss and the same gradients with and without it;
  * OpenAI's weights: with them, our model gives the logits of the reference implementation (transformers).
The last test downloads GPT-2 small (~550 MB, once, into the Hugging Face cache);
GPT2_ALL_SIZES=1 also checks medium, large and xl (~11 GB more).
"""
import os

import pytest
import torch

from gpt2xl import GPT, PRESETS, GPTConfig

TINY = GPTConfig(vocab_size=97, n_ctx=32, n_layer=2, n_head=4, n_embd=64)     # small enough for the CPU
PRETRAINED = list(PRESETS) if os.environ.get("GPT2_ALL_SIZES") else ["gpt2"]


@pytest.mark.parametrize("name", list(PRESETS))
def test_param_count(name):
    """As many parameters as the Hugging Face GPT-2 of the same size (built on "meta": no memory)."""
    from transformers import GPT2Config, GPT2LMHeadModel
    with torch.device("meta"):
        ours = GPT(GPTConfig.from_preset(name))
        reference = GPT2LMHeadModel(GPT2Config(**PRESETS[name]))
    assert ours.num_params() == sum(p.numel() for p in reference.parameters())


def test_causal():
    """Changing the token at position t changes the prediction at t, and none before t."""
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    tokens = torch.randint(0, TINY.vocab_size, (1, TINY.n_ctx))
    t = 20
    changed = tokens.clone()
    changed[0, t] = (tokens[0, t] + 1) % TINY.vocab_size
    with torch.no_grad():
        before, after = model(tokens)[0], model(changed)[0]
    torch.testing.assert_close(after[:, :t], before[:, :t], rtol=0, atol=1e-6)
    assert not torch.allclose(after[:, t], before[:, t])


def test_gradient_checkpointing():
    """Gradient checkpointing changes neither the loss nor the gradients."""
    torch.manual_seed(0)
    model = GPT(TINY)
    tokens = torch.randint(0, TINY.vocab_size, (2, TINY.n_ctx + 1))
    results = []
    for flag in (False, True):
        model.zero_grad()
        model.gradient_checkpointing = flag
        loss = model(tokens[:, :-1], tokens[:, 1:])[1]
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters()]))
    (loss_plain, grads_plain), (loss_ckpt, grads_ckpt) = results
    torch.testing.assert_close(loss_ckpt, loss_plain)
    for g_ckpt, g_plain in zip(grads_ckpt, grads_plain):
        torch.testing.assert_close(g_ckpt, g_plain)


@pytest.mark.parametrize("name", PRETRAINED)
def test_matches_openai(name):
    """With OpenAI's weights, our logits are those of transformers, and so is the predicted next token."""
    import tiktoken
    from transformers import GPT2LMHeadModel
    text = "Hello, I'm a language model, and I can"
    tokens = torch.tensor([tiktoken.get_encoding("gpt2").encode(text)])
    ours = GPT.from_pretrained(name)
    reference = GPT2LMHeadModel.from_pretrained(f"openai-community/{name}").eval()
    with torch.no_grad():
        logits, expected = ours(tokens)[0], reference(tokens).logits
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
    assert torch.equal(logits.argmax(-1), expected.argmax(-1))
