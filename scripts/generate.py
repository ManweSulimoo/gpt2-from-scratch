"""
generate.py -- Writes text with GPT-2 and the weights published by OpenAI.

    python scripts/generate.py "The meaning of life is"
    python scripts/generate.py "Once upon a time" --model gpt2-xl --max-new-tokens 200 --temperature 0.8 --top-k 50
    python scripts/generate.py "Hello" --temperature 0                     # greedy

The first use of a size downloads its weights into the Hugging Face cache (gpt2: 0.5 GB, gpt2-xl: 6.4 GB).
The texts are the result and go to stdout; the log (speed) goes to stderr: `> texts.txt` keeps the texts only.
"""
import argparse
import logging
import time

import tiktoken
import torch

from gpt2xl import GPT, PRESETS, generate
from gpt2xl.logging_utils import setup_logging

log = logging.getLogger("generate")


def main():
    """Command line: loads the model, writes num_samples continuations of the prompt and prints them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model", default="gpt2", choices=list(PRESETS))
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    setup_logging(log.name)

    enc = tiktoken.get_encoding("gpt2")
    model = GPT.from_pretrained(a.model).to(a.device)
    prompt = torch.tensor([enc.encode(a.prompt)] * a.num_samples, device=a.device)
    generator = torch.Generator(device=a.device).manual_seed(a.seed)
    t0 = time.perf_counter()
    out = generate(model, prompt, a.max_new_tokens, a.temperature, a.top_k, a.top_p, generator)
    seconds = time.perf_counter() - t0
    for row in out.tolist():
        print(enc.decode(row), end="\n\n---\n\n")
    n = a.num_samples * a.max_new_tokens
    log.info("%d tokens in %.1f s (%.0f tokens/s on %s)", n, seconds, n / seconds, a.device)


if __name__ == "__main__":
    main()
