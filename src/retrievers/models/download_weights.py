"""Download the encoder checkpoint from configs/model/encoder.yaml into model.weights_dir."""

import argparse
import os

from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

# Filter only relevant files
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model/encoder.yaml")
    parser.add_argument("--base-path", default=".")
    args = parser.parse_args()

    m = OmegaConf.load(args.config)
    out_dir = os.path.join(args.base_path, m.weights_dir)
    print(f"Downloading {m.hf_repo}@{m.hf_revision[:8]} to {out_dir}")
    snapshot_download(repo_id=m.hf_repo, revision=m.hf_revision, local_dir=out_dir, allow_patterns=FILES)

    missing = [f for f in FILES if not os.path.isfile(os.path.join(out_dir, f))]
    if missing:
        raise SystemExit(f"Missing after download: {missing}")
    for f in FILES:
        print(f"  {f:28s} {os.path.getsize(os.path.join(out_dir, f)) / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
