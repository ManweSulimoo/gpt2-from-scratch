"""
train.py -- Trains GPT-2 from scratch on shards of tokens (scripts/prepare_data.py).

    python scripts/train.py --data data/fineweb_edu --out runs/gpt2 --max-steps 19073          # GPT-2 small, 10 B tokens
    python scripts/train.py --data data/demo --out runs/demo --n-layer 6 --n-head 6 --n-embd 384 \
        --seq-len 512 --total-batch 32768 --max-steps 600 --max-lr 1e-3                       # a mini GPT, minutes
    ... --resume                                                                                # continues the run

Each step: the learning rate of the schedule, gradient accumulation up to --total-batch tokens, clipping,
AdamW. Writes <out>/log.jsonl (one line per step, with the validation loss and a sample from time to time),
<out>/checkpoint.pt (everything needed to resume) and <out>/train.log (the log, also shown on the console;
a resumed run appends to it).
"""
import argparse
import json
import logging
import time
from pathlib import Path

import torch

from gpt2xl import GPT, PRESETS, GPTConfig, generate
from gpt2xl.data import TokenLoader, gpt2_encoding
from gpt2xl.logging_utils import setup_logging
from gpt2xl.training import configure_optimizer, evaluate, load_checkpoint, lr_at, save_checkpoint, train_step

log = logging.getLogger("train")


def main():
    """Command line: builds the model, the optimizer and the loaders, then runs the steps."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder of the shards")
    ap.add_argument("--out", required=True, help="folder of the log and of the checkpoint")
    ap.add_argument("--model", default="gpt2", choices=list(PRESETS))
    ap.add_argument("--n-layer", type=int, help="overrides the size of --model")
    ap.add_argument("--n-head", type=int)
    ap.add_argument("--n-embd", type=int)
    ap.add_argument("--batch-size", type=int, default=16, help="B: sequences per micro-batch")
    ap.add_argument("--seq-len", type=int, default=1024, help="T: tokens per sequence")
    ap.add_argument("--total-batch", type=int, default=2**19, help="tokens per optimizer step (GPT-3 small: 0.5 M)")
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--warmup-steps", type=int, help="default: 375 M tokens as in GPT-3, at most a tenth of the run")
    ap.add_argument("--max-lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pt")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (CUDA)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(log.name, out / "train.log")

    sizes = {k: v for k, v in dict(n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd).items() if v is not None}
    config = GPTConfig.from_preset(a.model, vocab_size=50304, n_ctx=a.seq_len, **sizes)
    torch.manual_seed(a.seed)
    model = GPT(config).to(a.device)
    if a.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")      # TF32 for the float32 products
    optimizer = configure_optimizer(model, a.max_lr, a.weight_decay)
    train_loader = TokenLoader(a.data, "train", a.batch_size, a.seq_len)
    val_loader = TokenLoader(a.data, "val", a.batch_size, a.seq_len)
    if a.total_batch % (a.batch_size * a.seq_len):
        raise ValueError("--total-batch must be a multiple of --batch-size x --seq-len")
    grad_accum = a.total_batch // (a.batch_size * a.seq_len)
    warmup = a.warmup_steps if a.warmup_steps is not None else max(1, min(round(375e6 / a.total_batch),
                                                                          a.max_steps // 10))
    dtype = torch.bfloat16 if a.dtype == "bf16" else None
    checkpoint = out / "checkpoint.pt"
    start = load_checkpoint(checkpoint, model, optimizer, train_loader) if a.resume and checkpoint.exists() else 0
    trained = torch.compile(model) if a.compile else model
    enc = gpt2_encoding()
    prompt = torch.tensor([enc.encode("Hello, I'm a language model,")], device=a.device)
    log.info("%.1f M parameters on %s | %d micro-batches of %d x %d per step | warmup %d steps | from step %d",
             model.num_params() / 1e6, a.device, grad_accum, a.batch_size, a.seq_len, warmup, start)

    with open(out / "log.jsonl", "a") as metrics:
        for step in range(start, a.max_steps):
            t0 = time.perf_counter()
            lr = lr_at(step, a.max_lr, a.max_lr * a.min_lr_ratio, warmup, a.max_steps)
            loss, norm = train_step(trained, optimizer, train_loader, lr, grad_accum, a.device, dtype)
            seconds = time.perf_counter() - t0
            record = dict(step=step, loss=loss, lr=lr, grad_norm=norm, tokens_per_s=a.total_batch / seconds)
            last = step == a.max_steps - 1
            if step % a.eval_every == 0 or last:
                record["val_loss"] = evaluate(trained, val_loader, a.eval_batches, a.device, dtype)
                g = torch.Generator(device=a.device).manual_seed(a.seed)
                record["sample"] = enc.decode(generate(model, prompt, 32, top_k=50, generator=g)[0].tolist())
            message = (f"step {step:5d} | loss {loss:.4f} | lr {lr:.2e} | norm {norm:.2f} | "
                       f"{record['tokens_per_s']:,.0f} tokens/s")
            if "val_loss" in record:
                message += f" | val {record['val_loss']:.4f}\n    {record['sample']!r}"
            log.info(message)
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            if (step + 1) % a.save_every == 0 or last:
                save_checkpoint(checkpoint, model, optimizer, step + 1, train_loader)


if __name__ == "__main__":
    main()
