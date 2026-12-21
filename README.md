# GPT-2 XL from scratch

GPT-2, up to its largest size (XL, 1.5 billion parameters), written from scratch in PyTorch: the model,
text generation with a KV cache, the data pipeline and the training loop.

Loaded with the weights published by OpenAI, the model gives the same logits as the reference
implementation (Hugging Face `transformers`) and writes the same text in greedy generation; the test
suite checks both.

## Status

| Part | Status |
| --- | --- |
| Model, 4 sizes (`gpt2` to `gpt2-xl`) | done, checked against OpenAI's weights |
| Generation: KV cache, temperature, top-k, top-p | done, checked against `transformers` |
| Data: FineWeb-Edu to shards of GPT-2 tokens | done |
| Training loop: AdamW, warmup and cosine schedule, gradient accumulation, bf16, checkpoints | done, run end to end on a small 6-layer model |
| Training GPT-2 small (124 M) on 10 B tokens | next |
| Multi-GPU training, needed for XL | planned |

## Installation

```bash
git clone <repository url> && cd GPT2-XL
conda env create -f environment.yml
conda activate gpt2xl
pip install -e . --no-deps
```

`environment.yml` pins the exact versions the code is tested with (Python 3.12), all from conda-forge.
Only the package itself (`gpt2xl`, in `src/`) is installed with pip, in editable mode and without
dependencies, so that pip never replaces a conda package: `from gpt2xl import GPT` then works from any
script, test or notebook.

## Quick start

### Tests

```bash
python -m pytest                      # 18 tests; downloads GPT-2 small (0.55 GB) the first time
GPT2_ALL_SIZES=1 python -m pytest     # also checks medium, large and xl against OpenAI's weights (11 GB more)
```

### Generate text with OpenAI's weights

```bash
python scripts/generate.py "The meaning of life is" --temperature 0.8 --top-k 50
python scripts/generate.py "Once upon a time" --model gpt2-xl --max-new-tokens 200
```

The first use of a size downloads its weights into the Hugging Face cache. From Python:

```python
import tiktoken
import torch
from gpt2xl import GPT, generate

enc = tiktoken.get_encoding("gpt2")
model = GPT.from_pretrained("gpt2")             # gpt2, gpt2-medium, gpt2-large or gpt2-xl
prompt = torch.tensor([enc.encode("The meaning of life is")])
out = generate(model, prompt, max_new_tokens=50, temperature=0.8, top_k=50,
               generator=torch.Generator().manual_seed(0))
print(enc.decode(out[0].tolist()))
```

### Train from scratch

```bash
# a quick end-to-end run: 21 M tokens of FineWeb-Edu and a 6-layer GPT
python scripts/prepare_data.py --out data/demo --max-tokens 21000000 --val-tokens 1000000 --shard-size 10000000
python scripts/train.py --data data/demo --out runs/demo --n-layer 6 --n-head 6 --n-embd 384 \
    --seq-len 512 --batch-size 16 --total-batch 32768 --max-steps 600 --max-lr 1e-3 --eval-every 50

# GPT-2 small on the 10 B-token sample of FineWeb-Edu (28.5 GB of parquet files, 20 GB of token shards)
python scripts/prepare_data.py --out data/fineweb_edu
python scripts/train.py --data data/fineweb_edu --out runs/gpt2 --max-steps 19073
```

On a Mac with 36 GB of unified memory, add `--batch-size 8` to the GPT-2 small command: with the default
micro-batch of 16 × 1024 tokens, the memory overflows and the machine swaps. Gradient accumulation keeps
the same 0.5 M tokens per optimizer step.

`train.py` writes one JSON line per step to `<out>/log.jsonl` (loss, learning rate, gradient norm,
throughput; the validation loss and a generated sample at each evaluation) and a checkpoint to
`<out>/checkpoint.pt`, from which `--resume` continues. `python scripts/train.py --help` lists the options.

Every script logs its progress (date, level and source of each message) to the console, and `train.py` and
`prepare_data.py` also to `<out>/train.log` and `<out>/prepare_data.log`; a resumed run appends to its log.
`generate.py` writes the texts to stdout and its log to stderr, so that `> texts.txt` keeps the texts only.

## How it works

### Model: `src/gpt2xl/model.py`

A stack of identical decoder blocks that predicts the next token at every position:

```
tokens (B, T) -> token + position embeddings -> n_layer x [x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))]
              -> final LayerNorm -> logits (B, T, vocab_size)
```

| Size | Layers | Heads | Width | Parameters |
| --- | --- | --- | --- | --- |
| `gpt2` | 12 | 12 | 768 | 124 M |
| `gpt2-medium` | 24 | 16 | 1024 | 355 M |
| `gpt2-large` | 36 | 20 | 1280 | 774 M |
| `gpt2-xl` | 48 | 25 | 1600 | 1558 M |

The architecture is GPT-2's:

- pre-norm blocks (LayerNorm before the attention and the MLP) and a final LayerNorm;
- 1024 learned position embeddings;
- GELU with the tanh approximation;
- an output layer that shares its weights with the token embedding;
- weights drawn from N(0, 0.02), with the projections into the residual stream scaled by 1/√(2·n_layer).

The implementation is written for speed, without changing the computation:

- one linear layer for Q, K and V;
- `F.scaled_dot_product_attention` (FlashAttention on NVIDIA GPUs), which never stores the T × T attention matrix;
- a KV cache for generation (`src/gpt2xl/generation.py`), with a causal mask aligned on the last keys;
- the vocabulary padded to 50,304 (a multiple of 128) when training from scratch;
- optional gradient checkpointing.

`GPT.from_pretrained` loads OpenAI's weights from the Hugging Face Hub: the tensors have the same names,
and the four "Conv1D" weights of each block are transposed.

### Data: `src/gpt2xl/data.py`

FineWeb-Edu (`sample-10BT`) is read from its parquet files and tokenized on every CPU core with GPT-2's
tokenizer (tiktoken). Each document is preceded by `<|endoftext|>`, and the tokens are written as shards of
100 M uint16 tokens; the first 10 M tokens form the validation set. `TokenLoader` reads the shards in order
and serves `(x, y)` batches, `y` being `x` shifted by one token.

### Training: `src/gpt2xl/training.py`

The settings of GPT-3 small, as in the GPT-2 reproductions listed below:

- AdamW (β₁ = 0.9, β₂ = 0.95), weight decay 0.1 on the weight matrices only;
- learning rate: linear warmup over 375 M tokens, then cosine decay to 10 % of the maximum (6 × 10⁻⁴ for GPT-2 small);
- batches of 2¹⁹ ≈ 0.5 M tokens, through gradient accumulation;
- gradient norm clipped to 1, matrix products in bf16;
- checkpoints holding the weights, the optimizer state, the step and the position in the data.

## Tests

| File | What it checks |
| --- | --- |
| `tests/test_model.py` | parameter counts of the 4 sizes against `transformers`; causality; gradient checkpointing changes nothing; logits identical to `transformers` with OpenAI's weights |
| `tests/test_generation.py` | the KV cache gives the logits of a full pass; top-k and top-p draw only among the tokens they keep; seeded sampling is reproducible; greedy generation identical to `transformers` |
| `tests/test_training.py` | parquet reading and sharding; the loader; the learning-rate schedule; the optimizer groups; the loop learns a toy sequence; resuming from a checkpoint gives exactly the weights of an uninterrupted run |

## Reproducibility

- Data preparation is deterministic: the corpus files are read in a fixed order, and two preparations write
  the same tokens.
- Sampling is reproducible with a seeded generator (`--seed` in `scripts/generate.py`).
- Training is bitwise reproducible on CPU (`test_checkpoint_resume`). GPU kernels are not guaranteed to be
  deterministic: on Apple GPUs, bf16 runs differ slightly from one run to the next, while float32
  (`--dtype fp32`, slower) was bitwise reproducible in a manual check; on NVIDIA GPUs, PyTorch uses
  non-deterministic kernels by default.

## Hardware

- Inference: GPT-2 XL takes about 6 GB in float32 and runs on a laptop, including Apple GPUs through MPS.
- Training: the weights, the gradients and the two AdamW moments take 16 bytes per parameter in float32,
  about 25 GB for XL before any activation. A laptop trains the small sizes; XL needs a multi-GPU node
  ([llm.c](https://github.com/karpathy/llm.c/discussions/677) reproduced it on 8 H100 GPUs in 24 hours).

## Project structure

```
GPT2-XL/
├── src/gpt2xl/
│   ├── config.py         hyperparameters and the 4 GPT-2 sizes
│   ├── model.py          the model and the loading of OpenAI's weights
│   ├── generation.py     KV cache, sampling and the generation loop
│   ├── data.py           corpus reading, token shards and the batch loader
│   ├── training.py       optimizer, learning-rate schedule, training step, checkpoints
│   └── logging_utils.py  the log of the scripts: console and file
├── scripts/
│   ├── generate.py       generate text
│   ├── prepare_data.py   download and tokenize the corpus
│   └── train.py          train a model
├── tests/                test_model.py, test_generation.py, test_training.py
├── pyproject.toml
├── environment.yml
└── LICENSE
```

## References

- A. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): GPT-2.
- A. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- T. Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165): GPT-3, whose training settings are used here.
- G. Penedo et al. (2024), [The FineWeb Datasets](https://arxiv.org/abs/2406.17557): FineWeb-Edu.
- A. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT), [build-nanogpt](https://github.com/karpathy/build-nanogpt) and [llm.c](https://github.com/karpathy/llm.c): the GPT-2 reproductions whose conventions (module names, token shards, training settings) this project follows.

## License

MIT, see [LICENSE](LICENSE).
