"""
Tests of the data and of the training loop (pytest). Each one checks the code against an independent reference:
  * parquet_texts: the texts of parquet files come back in order, file after file;
  * write_shards: the shards hold exactly the tokens of the documents, each one preceded by <|endoftext|>;
  * loader: targets = inputs shifted by one token, consecutive batches, next shard, a position that can be saved;
  * learning rate: linear warmup up to the maximum, then cosine decay down to the minimum;
  * optimizer: weight decay on the matrices only, every parameter in exactly one group;
  * the loop learns: a small model memorises a short repeated sequence;
  * a checkpoint resumes the training exactly where it stopped.
"""
import numpy as np
import pytest
import torch

from gpt2xl import GPT, GPTConfig
from gpt2xl.data import EOT, TokenLoader, gpt2_encoding, parquet_texts, write_shards
from gpt2xl.training import configure_optimizer, load_checkpoint, lr_at, save_checkpoint, train_step

TINY = GPTConfig(vocab_size=97, n_ctx=32, n_layer=2, n_head=4, n_embd=64)


def save_shards(folder, arrays):
    """Writes token arrays as shards: the first one is the validation set, the others the training set."""
    for i, tokens in enumerate(arrays):
        np.save(folder / f"{'val' if i == 0 else 'train'}_{i:06d}.npy", np.asarray(tokens, dtype=np.uint16))


def test_parquet_texts(tmp_path):
    """The texts of two parquet files come back in order, across the groups of 1024 rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    texts = [f"document {i}" for i in range(2500)]
    paths = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    for path, part in zip(paths, [texts[:1500], texts[1500:]]):
        pq.write_table(pa.table({"id": range(len(part)), "text": part}), path)
    assert list(parquet_texts(paths)) == texts


def test_write_shards(tmp_path):
    """The shards hold the tokens of the documents, each one preceded by <|endoftext|>, cut as requested."""
    texts = ["Hello world.", "GPT-2 from scratch.", "A third document, a little longer."] * 10
    paths = write_shards(texts, tmp_path, shard_size=50, val_tokens=20, processes=2)
    expected = np.concatenate([[EOT, *gpt2_encoding().encode_ordinary(t)] for t in texts])
    assert np.array_equal(np.concatenate([np.load(p) for p in paths]), expected)
    assert paths[0].name == "val_000000.npy" and len(np.load(paths[0])) == 20
    assert all(len(np.load(p)) == 50 for p in paths[1:-1])


def test_loader(tmp_path):
    """Targets = inputs shifted by one; consecutive batches; the next shard when one runs out; resumable."""
    save_shards(tmp_path, [np.arange(0, 50), np.arange(50, 150), np.arange(150, 250)])   # tokens 0, 1, 2, ...
    loader = TokenLoader(tmp_path, "train", batch_size=2, seq_len=8)
    batches = [loader.next_batch() for _ in range(7)]
    for x, y in batches:
        assert x.shape == y.shape == (2, 8) and torch.equal(y, x + 1)        # each target is the next token
    assert batches[0][0][0, 0] == 50 and batches[1][0][0, 0] == 66           # 16 tokens further on
    assert batches[6][0][0, 0] == 150                     # 6 batches fit in the first shard, then the next shard
    state = loader.state()
    expected = loader.next_batch()[0]
    loader.load_state(state)
    assert torch.equal(loader.next_batch()[0], expected)                     # a saved position gives the same batch


def test_lr_schedule():
    """Linear warmup up to max_lr, then cosine decay down to min_lr, never going up again."""
    lrs = [lr_at(s, max_lr=1.0, min_lr=0.1, warmup_steps=10, max_steps=100) for s in range(120)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)     # 0.1, 0.2, ..., 1.0
    assert lrs[10] == pytest.approx(1.0) and lrs[55] == pytest.approx(0.55)   # halfway: the mean of the two
    assert lrs[100] == lrs[119] == 0.1
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def test_optimizer_groups():
    """Weight decay on the matrices only; every parameter in exactly one group, the tied one included."""
    model = GPT(TINY)
    decay, no_decay = configure_optimizer(model, lr=1e-3).param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in decay["params"]) and all(p.dim() == 1 for p in no_decay["params"])
    ids = [id(p) for group in (decay, no_decay) for p in group["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))


def test_training_learns(tmp_path):
    """A small model memorises a repeated sequence of 40 tokens: the loss falls from ln(97) to near 0."""
    pattern = np.random.default_rng(0).integers(0, TINY.vocab_size, 40)
    save_shards(tmp_path, [np.tile(pattern, 10), np.tile(pattern, 50)])
    torch.manual_seed(0)
    model = GPT(TINY)
    optimizer = configure_optimizer(model, lr=1e-2)
    loader = TokenLoader(tmp_path, "train", batch_size=4, seq_len=32)
    losses = [train_step(model, optimizer, loader, lr=1e-2)[0] for _ in range(80)]
    assert losses[0] > 4 and losses[-1] < 0.1


def test_checkpoint_resume(tmp_path):
    """6 steps in one go, or 3 steps, a checkpoint, then 3 more steps: exactly the same weights."""
    tokens = np.random.default_rng(1).integers(0, TINY.vocab_size, 5000)
    save_shards(tmp_path, [tokens, tokens])

    def setup():
        torch.manual_seed(0)
        model = GPT(TINY)
        return model, configure_optimizer(model, lr=1e-3), TokenLoader(tmp_path, "train", 4, 32)

    def run(model, optimizer, loader, steps):
        for step in steps:
            train_step(model, optimizer, loader, lr=lr_at(step, 1e-3, 1e-4, 2, 6), grad_accum=2)

    straight = setup()
    run(*straight, range(6))
    first = setup()
    run(*first, range(3))
    save_checkpoint(tmp_path / "checkpoint.pt", first[0], first[1], 3, first[2])
    resumed = setup()
    start = load_checkpoint(tmp_path / "checkpoint.pt", *resumed)
    run(*resumed, range(start, 6))
    assert start == 3
    for a, b in zip(straight[0].parameters(), resumed[0].parameters()):
        assert torch.equal(a, b)
