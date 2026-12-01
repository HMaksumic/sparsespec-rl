#!/usr/bin/env python3
"""Reuse a complete local Qwen checkpoint; download/resume only when incomplete."""

import argparse
import json
from pathlib import Path


def model_ready(path):
    """Check local completeness, including every indexed shard, without network I/O.

    Nonempty files establish availability, not cryptographic weight integrity.
    """
    path = Path(path)
    try:
        index = path / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        files = ["config.json", "tokenizer.json", "tokenizer_config.json", *shards]
        return bool(shards) and all((path / name).is_file() and (path / name).stat().st_size > 0 for name in files)
    except (OSError, ValueError, KeyError):
        return False


def ensure_model(path, check_only=False):
    """Reuse complete assets; only login-node setup may download/resume missing ones."""
    path = Path(path)
    if not model_ready(path):
        if check_only:
            # Allocated GPU time should run tests, not wait on downloads. Surface
            # missing preparation immediately so the login-node setup can fix it.
            raise SystemExit(f"Incomplete model at {path}; run scripts/prepare_inference.sh on the login node first.")
        from huggingface_hub import snapshot_download
        print(f"Downloading/resuming Qwen/Qwen3-1.7B into {path}", flush=True)
        snapshot_download(repo_id="Qwen/Qwen3-1.7B", local_dir=str(path),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        if not model_ready(path):
            raise RuntimeError(f"Model download is incomplete: {path}")
    print(f"Using local Qwen model: {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    ensure_model(args.path, args.check_only)
