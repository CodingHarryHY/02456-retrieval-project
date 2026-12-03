"""Score every retriever on one split. Usage: python -m src.evaluation.evaluate dataset=fiqa methods=[bm25]"""

import gc
import json
import os
import time
from contextlib import nullcontext

import hydra
import torch

from src.data_utils.corpus import Corpus
from src.evaluation.metrics import aggregateConfusionMatrix
from src.evaluation.retrieval import build_retriever, evaluate_retrieved, retrieve
from src.training.data import corpus_documents, make_splits, to_queries
from src.training.encoders import resolve_device


def _update_json(path: str, key: str, value) -> None:
    """Results of every method live in one file; re-running a single method only replaces its entry."""
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[key] = value
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def run(cfg):
    device = resolve_device(cfg.device)
    os.makedirs(cfg.results_dir, exist_ok=True)
    corpus = Corpus(cfg.dataset.name, os.path.join(cfg.base_path, cfg.data_dir))
    split = make_splits(corpus, cfg.dataset.get("val_size"), cfg.seed)[cfg.split]
    queries = to_queries(split, cfg.max_queries)
    documents = corpus_documents(corpus, queries, cfg.max_docs, cfg.seed)
    max_k = max(cfg.ks)
    print(f"{cfg.dataset.name}/{cfg.split}: {len(queries)} queries, {len(documents)} documents, device={device}")

    for name in cfg.methods:
        t0 = time.perf_counter()
        bf16 = cfg.precision == "bf16" and device.startswith("cuda") and name.startswith("dpr")
        with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
            retriever = build_retriever(name, cfg, documents, device)
            if retriever is None:
                continue
            retrieved = retrieve(retriever, queries, k=max_k)
        metrics, relevancies = evaluate_retrieved(retrieved, queries, cfg.ks)
        confusion = aggregateConfusionMatrix(relevancies, queries, cfg.confusion_k, len(documents))
        seconds = time.perf_counter() - t0
        print(f"[{name}] {seconds:.0f}s " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)

        _update_json(
            os.path.join(cfg.results_dir, "metrics.json"),
            name,
            {
                **metrics,
                f"confusion@{cfg.confusion_k}": confusion,
                "split": cfg.split,
                "n_queries": len(queries),
                "n_documents": len(documents),
                "seconds": seconds,
            },
        )
        # rank of the first relevant document (null = not in top max_k), for per-query comparisons
        _update_json(
            os.path.join(cfg.results_dir, "ranks.json"),
            name,
            {q.id: next((r for r, rel in enumerate(rels, 1) if rel), None) for q, rels in zip(queries, relevancies)},
        )
        _update_json(
            os.path.join(cfg.results_dir, "examples.json"),
            name,
            [
                {
                    "query_id": q.id,
                    "question": q.getQuery(),
                    "relevant": q.relevant_document_ids,
                    "top5": [
                        {"doc_id": d.GetId(), "relevant": q.isDocumentRelevant(d), "text": d.GetText()[:300]}
                        for d in docs[:5]
                    ],
                }
                for q, docs in list(zip(queries, retrieved))[: cfg.n_examples]
            ],
        )
        del retriever
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


@hydra.main(config_path="../../configs", config_name="evaluate", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
