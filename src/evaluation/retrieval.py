"""Builds any of the compared retrievers and scores it with src.evaluation.metrics."""

import os

from src.data_utils.document import Document
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.retrievers.encoder_adapter import TransformerEncoderAdapter
from src.retrievers.tf_idf import TFIDF
from src.training.encoders import load_encoders


def dense_retriever(query_encoder, doc_encoder, documents: list[Document], batch_size: int = 64) -> DPR:
    """FAISS inner-product index over documents encoded by doc_encoder. Cosine similarity, as in training."""
    return DPR(
        query_encoder=TransformerEncoderAdapter(query_encoder, "query"),
        doc_encoder=TransformerEncoderAdapter(doc_encoder, "doc"),
        documents=documents,
        batch_size=batch_size,
    )


def build_retriever(name: str, cfg, documents: list[Document], device: str):
    """tf_idf | bm25 | dpr_pretrained | a key of cfg.finetuned. Returns None if a checkpoint is missing."""
    rows = [{"text": [d.GetText()], "document_id": [d.GetId()]} for d in documents]
    if name == "tf_idf":
        return TFIDF(documents=rows)
    if name == "bm25":
        return BM25(documents=rows, k1=cfg.bm25.k1, b=cfg.bm25.b)
    if name == "dpr_pretrained":
        ckpt = None
    elif name in cfg.finetuned:
        ckpt = cfg.finetuned[name]
        if not os.path.isfile(os.path.join(ckpt, "query_encoder.pt")):
            print(f"[{name}] no checkpoint at {ckpt}, skipping")
            return None
    else:
        raise ValueError(f"Unknown method {name!r}")
    query_encoder, doc_encoder = load_encoders(cfg, ckpt, device)
    return dense_retriever(query_encoder, doc_encoder, documents, cfg.batch_size)


def retrieve(retriever, queries: list[Query], k: int, chunk_size: int = 256) -> list[list[Document]]:
    """Top-k documents per query. Chunked: TF-IDF/BM25 build a dense [queries x documents] score matrix."""
    out = []
    for start in range(0, len(queries), chunk_size):
        out += retriever.Lookup([q.getQuery() for q in queries[start : start + chunk_size]], k=k)
    return out


def evaluate_retrieved(retrieved: list[list[Document]], queries: list[Query], ks) -> tuple[dict, list[list[bool]]]:
    relevancies = [[q.isDocumentRelevant(d) for d in docs] for docs, q in zip(retrieved, queries)]
    metrics = {}
    for k in ks:
        metrics.update(Evaluate(relevancies, queries, k=k))
    return metrics, relevancies
