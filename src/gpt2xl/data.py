"""
data.py -- From text to training batches: shards of tokens on disk, read back as (input, target) pairs.

    documents -> GPT-2 tokenizer -> <|endoftext|> doc <|endoftext|> doc ... -> shards of uint16 tokens (.npy)
    shards    -> B x T + 1 consecutive tokens -> x = tokens[:-1], y = tokens[1:], each of shape (B, T)

  * uint16: the 50,257 token ids fit in 16 bits, half the size of int32 on disk and in memory;
  * the documents are joined end to end, each one preceded by <|endoftext|>: no padding, every position trains;
  * the first shard is the validation set, the others the training set; they are read in order, so each
    token is seen once per pass over the data.
"""
import functools
import itertools
import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch

EOT = 50256                     # <|endoftext|>: the separator between documents
log = logging.getLogger(__name__)


def parquet_texts(paths, column="text"):
    """The texts of parquet files, file after file, read 1024 rows at a time (never a whole file in memory).

    Args:
        paths (iterable): paths of the parquet files; a generator may download each file when it is reached.
        column (str): column holding the texts.

    Yields:
        str: one document.
    """
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=[column]):
            yield from batch.column(column).to_pylist()


@functools.lru_cache(maxsize=None)
def gpt2_encoding():
    """The GPT-2 tokenizer (tiktoken), created once per process."""
    return tiktoken.get_encoding("gpt2")


def tokenize(text):
    """Token ids of one document, preceded by <|endoftext|>, as uint16 (array of shape (n + 1,))."""
    return np.array([EOT, *gpt2_encoding().encode_ordinary(text)], dtype=np.uint16)


def write_shards(texts, out_dir, shard_size=10**8, val_tokens=10**7, max_tokens=None, processes=None):
    """Tokenizes documents on every core and writes the tokens in shards.

    The first val_tokens tokens go to val_000000.npy (validation), the next ones to train_000001.npy,
    train_000002.npy, ... of shard_size tokens each. A document may run over two shards.

    Args:
        texts (iterable of str): the documents.
        out_dir (str or Path): folder of the shards, created if needed.
        shard_size (int): tokens per training shard.
        val_tokens (int): tokens of the validation shard.
        max_tokens (int or None): stop after this many tokens in all; None: every document.
        processes (int or None): number of tokenizing processes; None: one per CPU core.

    Returns:
        list: paths of the shards written, validation first.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer = np.empty(max(shard_size, val_tokens), dtype=np.uint16)
    filled, total, paths = 0, 0, []
    with mp.Pool(processes) as pool:
        # The documents go to the pool in groups of 1024: given the whole iterable, Pool.imap would read it
        # ahead without limit, downloading a streamed corpus far beyond max_tokens.
        for group in _groups(texts, 1024):
            for tokens in pool.imap(tokenize, group, chunksize=16):
                if max_tokens is not None:
                    tokens = tokens[:max_tokens - total]
                while len(tokens):
                    capacity = val_tokens if not paths else shard_size
                    take = min(len(tokens), capacity - filled)
                    buffer[filled:filled + take] = tokens[:take]
                    filled, total, tokens = filled + take, total + take, tokens[take:]
                    if filled == capacity:                      # the shard is full: write it
                        paths.append(_save(out_dir, len(paths), buffer[:capacity]))
                        filled = 0
            if max_tokens is not None and total >= max_tokens:
                break
    if filled:
        paths.append(_save(out_dir, len(paths), buffer[:filled]))
    return paths


def _groups(iterable, size):
    """The items of iterable in lists of size items (the last one shorter), read one list at a time."""
    iterator = iter(iterable)
    while group := list(itertools.islice(iterator, size)):
        yield group


def _save(out_dir, index, tokens):
    """Writes one shard (the first one is the validation set) and returns its path."""
    path = Path(out_dir) / f"{'val' if index == 0 else 'train'}_{index:06d}.npy"
    np.save(path, tokens)
    log.info("%s: %d tokens", path.name, len(tokens))
    return path


class TokenLoader:
    """Serves batches (x, y) of shape (B, T) from the shards of one split, read in order; y is x shifted by
    one token.

    Each batch takes B x T + 1 consecutive tokens, and the next one starts B x T tokens further. With several
    processes (one per GPU), process rank reads every world_size-th batch, so that they never overlap.

    Attributes:
        paths (list): the shards of the split, in order.
        shard (int): index of the shard being read.
        position (int): where the next batch starts in that shard.
    """

    def __init__(self, data_dir, split, batch_size, seq_len, rank=0, world_size=1):
        """Opens the first shard of the split.

        Args:
            data_dir (str or Path): folder of the shards (write_shards).
            split (str): "train" or "val".
            batch_size (int): B, sequences per batch.
            seq_len (int): T, tokens per sequence.
            rank (int): index of this process among the world_size processes (0 on a single device).
            world_size (int): number of processes reading the same split.
        """
        self.paths = sorted(Path(data_dir).glob(f"{split}_*.npy"))
        if not self.paths:
            raise FileNotFoundError(f"no {split}_*.npy shard in {data_dir}")
        self.B, self.T, self.rank, self.world_size = batch_size, seq_len, rank, world_size
        self.reset()

    def reset(self):
        """Back to the start of the first shard."""
        self.load_state({"shard": 0, "position": self.rank * self.B * self.T})

    def next_batch(self):
        """The next batch: (x, y), two int64 tensors of shape (B, T), on the CPU."""
        n = self.B * self.T
        chunk = torch.from_numpy(self.tokens[self.position:self.position + n + 1].astype(np.int64))
        self.position += n * self.world_size
        if self.position + n + 1 > len(self.tokens):           # the next batch would not fit: next shard
            self.load_state({"shard": (self.shard + 1) % len(self.paths), "position": self.rank * n})
        return chunk[:-1].view(self.B, self.T), chunk[1:].view(self.B, self.T)

    def state(self):
        """Where the loader stands, to save in a checkpoint: {"shard", "position"}."""
        return {"shard": self.shard, "position": self.position}

    def load_state(self, state):
        """Moves the loader to a position given by state()."""
        self.shard, self.position = state["shard"], state["position"]
        self.tokens = np.load(self.paths[self.shard], mmap_mode="r")      # read from disk only when needed
        if self.position + self.B * self.T + 1 > len(self.tokens):
            raise ValueError(f"{self.paths[self.shard]} holds {len(self.tokens)} tokens, too few for a batch")
