"""Splits, queries, training pairs and the document list, shared by training, evaluation and figures."""

import random
from dataclasses import dataclass

import torch
from datasets import Dataset

from src.data_utils.corpus import Corpus
from src.data_utils.dataset import DocumentDataset
from src.data_utils.document import Document
from src.data_utils.query import Query


@dataclass(frozen=True)
class Pair:
    query: str
    doc: str
    doc_id: str
    relevant: frozenset  # every document id relevant to the query, to mask in-batch false negatives


def make_splits(corpus: Corpus, val_size: int | None, seed: int) -> dict[str, Dataset]:
    """
    train / val / test. FiQA ships all three. SQuAD has no test split: its validation split becomes the
    test set and `val_size` questions held out from train become the validation set (for model selection).
    """
    if corpus.test is not None:
        return {"train": corpus.train, "val": corpus.val, "test": corpus.test}
    if not val_size:
        raise ValueError(f"{corpus.dataset_name} has no test split, set dataset.val_size")
    shuffled = corpus.train.shuffle(seed=seed)
    return {
        "train": shuffled.select(range(val_size, len(shuffled))),
        "val": shuffled.select(range(val_size)),
        "test": corpus.val,
    }


def to_queries(split: Dataset, max_queries: int | None = None) -> list[Query]:
    if max_queries is not None:
        split = split.select(range(min(max_queries, len(split))))
    return [
        Query(text, id=qid, relevant_document_ids=list(doc_ids))
        for text, qid, doc_ids in zip(split["question"], split["query_id"], split["document_id"])
    ]


def to_pairs(split: Dataset) -> list[Pair]:
    """One (question, relevant passage) pair per relevant document."""
    return [
        Pair(question, text, doc_id, frozenset(doc_ids))
        for question, texts, doc_ids in zip(split["question"], split["text"], split["document_id"])
        for text, doc_id in zip(texts, doc_ids)
    ]


def false_negative_mask(batch: list[Pair]) -> torch.Tensor:
    """[B, B] bool, True where passage j (j != i) is also relevant to query i, e.g. a SQuAD paragraph shared
    by two questions in the batch. Those passages must not be used as negatives."""
    return torch.tensor([[i != j and b.doc_id in a.relevant for j, b in enumerate(batch)] for i, a in enumerate(batch)])


def corpus_documents(
    corpus: Corpus, queries: list[Query] | None = None, max_docs: int | None = None, seed: int = 0
) -> list[Document]:
    """Every unique document. With max_docs (smoke tests): all documents relevant to `queries` plus random others."""
    docs = DocumentDataset(corpus.all_documents).GetDocuments()
    if max_docs is None or max_docs >= len(docs):
        return docs
    needed = {d for q in queries or [] for d in q.relevant_document_ids}
    others = [d for d in docs if d.GetId() not in needed]
    random.Random(seed).shuffle(others)
    return [d for d in docs if d.GetId() in needed] + others[: max(0, max_docs - len(needed))]
