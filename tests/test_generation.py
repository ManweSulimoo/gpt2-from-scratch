"""
Tests of the generation (pytest). Each one checks the code against an independent reference:
  * KV cache: a prompt, then a chunk of tokens, then one token at a time give the logits of a full pass;
  * sampling: temperature 0, top-k and top-p never draw outside the tokens they keep;
  * reproducibility: the same random seed writes the same text;
  * OpenAI's weights: greedy generation writes the same tokens as transformers.
"""
import torch

from gpt2xl import GPT, GPTConfig, KVCache, generate, sample

TINY = GPTConfig(vocab_size=97, n_ctx=32, n_layer=2, n_head=4, n_embd=64)


def test_cache_matches_full_forward():
    """Through the KV cache (prompt, a chunk of 4 tokens, then one at a time), the logits of a full pass."""
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    tokens = torch.randint(0, TINY.vocab_size, (2, TINY.n_ctx))
    pieces = [(0, 5), (5, 9)] + [(t, t + 1) for t in range(9, TINY.n_ctx)]     # (start, end) of each call
    cache = KVCache(TINY)
    with torch.no_grad():
        full = model(tokens)[0]
        cached = torch.cat([model(tokens[:, a:b], cache=cache)[0] for a, b in pieces], dim=1)
    last = [b - 1 for _, b in pieces]               # with a cache, each call returns its last position only
    torch.testing.assert_close(cached, full[:, last], rtol=1e-5, atol=1e-5)


def test_sample_filters():
    """Temperature 0 takes the most likely token; top-k and top-p draw only among the tokens they keep."""
    logits = torch.tensor([[0.05, 0.5, 0.15, 0.3]]).log()         # most likely: token 1, then 3, 2, 0
    g = torch.Generator().manual_seed(0)
    assert sample(logits, temperature=0).item() == 1
    assert {sample(logits, top_k=2, generator=g).item() for _ in range(500)} == {1, 3}
    assert {sample(logits, top_p=0.7, generator=g).item() for _ in range(500)} == {1, 3}   # 0.5, then 0.5 + 0.3
    assert {sample(logits, generator=g).item() for _ in range(500)} == {0, 1, 2, 3}       # no filter


def test_generate_reproducible():
    """The same seed writes the same tokens, another seed other tokens; the training mode is restored."""
    torch.manual_seed(0)
    model = GPT(TINY)
    prompt = torch.randint(0, TINY.vocab_size, (2, 4))
    runs = [generate(model, prompt, 20, top_k=10, generator=torch.Generator().manual_seed(seed)) for seed in (1, 1, 2)]
    assert runs[0].shape == (2, 24) and torch.equal(runs[0][:, :4], prompt)
    assert torch.equal(runs[0], runs[1]) and not torch.equal(runs[0], runs[2])
    assert model.training


def test_greedy_matches_transformers():
    """With OpenAI's weights, greedy generation through the KV cache writes the tokens of transformers."""
    import tiktoken
    from transformers import GPT2LMHeadModel
    prompt = torch.tensor([tiktoken.get_encoding("gpt2").encode("The meaning of life is")])
    ours = generate(GPT.from_pretrained("gpt2"), prompt, 30, temperature=0)
    reference = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").generate(
        prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=30, do_sample=False, pad_token_id=50256)
    assert torch.equal(ours, reference)
