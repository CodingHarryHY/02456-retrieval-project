"""Fine-tune the DPR bi-encoder. Usage: python -m src.training.train dataset=fiqa train.epochs=3"""

import os
import random

import hydra
import torch
from omegaconf import OmegaConf

from src.data_utils.corpus import Corpus
from src.training.data import corpus_documents, make_splits, to_pairs, to_queries
from src.training.encoders import load_encoders, resolve_device
from src.training.trainer import DPRTrainer


def run(cfg):
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = cfg.train.output_dir
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"), resolve=True)

    corpus = Corpus(cfg.dataset.name, os.path.join(cfg.base_path, cfg.data_dir))
    splits = make_splits(corpus, cfg.dataset.get("val_size"), cfg.seed)
    pairs = to_pairs(splits["train"])
    if cfg.train.max_train_pairs:
        pairs = random.Random(cfg.seed).sample(pairs, min(cfg.train.max_train_pairs, len(pairs)))
    val_queries = to_queries(splits["val"], cfg.train.max_val_queries)
    documents = corpus_documents(corpus, val_queries, cfg.max_docs, cfg.seed)
    print(
        f"{cfg.dataset.name}: {len(pairs)} training pairs, {len(val_queries)} val queries, "
        f"{len(documents)} documents, device={device}",
        flush=True,
    )

    query_encoder, doc_encoder = load_encoders(cfg, None, device, shared=cfg.train.shared_encoder)
    trainer = DPRTrainer(query_encoder, doc_encoder, cfg.train, device)
    trainer.fit(pairs, documents, val_queries, out_dir)


@hydra.main(config_path="../../configs", config_name="dpr_train", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
