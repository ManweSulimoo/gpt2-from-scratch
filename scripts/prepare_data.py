"""
prepare_data.py -- Downloads a text corpus and writes it as shards of GPT-2 tokens (gpt2xl.data).

    python scripts/prepare_data.py --out data/demo --max-tokens 21000000 --val-tokens 1000000   # demo: 1 file
    python scripts/prepare_data.py --out data/fineweb_edu                                        # ~10 B tokens

FineWeb-Edu (HuggingFaceFW/fineweb-edu, folder sample/10BT: 14 parquet files, 28.5 GB): web pages filtered for
their educational value, the corpus of Karpathy's GPT-2 reproductions. Each file is downloaded when it is
reached and kept in the Hugging Face cache: a demo downloads only the first file, a rerun nothing.
The log (one line per shard written) goes to the console and to <out>/prepare_data.log.
"""
import argparse
import logging
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from gpt2xl.data import parquet_texts, write_shards
from gpt2xl.logging_utils import setup_logging

log = logging.getLogger("prepare_data")


def downloaded(repo, files):
    """Downloads each file of a dataset repository when it is reached, and yields its local path."""
    for name in files:
        yield hf_hub_download(repo, name, repo_type="dataset")


def main():
    """Command line: lists the parquet files, then tokenizes their texts on every core and writes the shards."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder of the shards, e.g. data/fineweb_edu")
    ap.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--folder", default="sample/10BT")
    ap.add_argument("--max-tokens", type=int, default=None, help="stop after this many tokens")
    ap.add_argument("--val-tokens", type=int, default=10**7)
    ap.add_argument("--shard-size", type=int, default=10**8)
    ap.add_argument("--processes", type=int, default=None, help="default: one per CPU core")
    a = ap.parse_args()
    setup_logging(log.name, Path(a.out) / "prepare_data.log")

    files = sorted(f.path for f in HfApi().list_repo_tree(a.repo, path_in_repo=a.folder, repo_type="dataset")
                   if f.path.endswith(".parquet"))
    log.info("%d parquet files in %s/%s", len(files), a.repo, a.folder)
    t0 = time.perf_counter()
    texts = parquet_texts(downloaded(a.repo, files))
    paths = write_shards(texts, a.out, a.shard_size, a.val_tokens, a.max_tokens, a.processes)
    log.info("%d shards in %s (%.0f s)", len(paths), a.out, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
