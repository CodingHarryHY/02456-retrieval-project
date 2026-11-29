"""Sanity checks for the preprocessed retrieval datasets."""

import argparse
import os
import statistics
import sys
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from src.data_utils.corpus import Corpus
from src.data_utils.dataset import DocumentDataset

EXPECTED_ROWS = {
    "fiqa": {"train": 5498, "validation": 500, "test": 648},
    "squad": {"train": 87599, "validation": 10570},
}
REQUIRED_COLS = {"question", "text", "query_id", "document_id"}


def verify(name: str, data_dir: str) -> bool:
    problems = {}  # kind -> [count, 1st example]

    def fail(kind, example=""):
        problems.setdefault(kind, [0, example])[0] += 1

    corpus = Corpus(name, data_dir)

    # 1. Splits and columns
    rows = {k: v.num_rows for k, v in corpus.ds.items()}
    if rows != EXPECTED_ROWS[name]:
        fail("split sizes differ from expected", f"{rows} vs {EXPECTED_ROWS[name]}")
    for split, d in corpus.ds.items():
        if REQUIRED_COLS - set(d.column_names):
            fail("missing columns", f"{split}: {REQUIRED_COLS - set(d.column_names)}")
    if problems:
        return report(name, problems, {})

    # 2. Row format and ID consistency
    query_ids, id_to_text, text_to_id, docs_per_split = [], {}, {}, {}
    n_rel = []
    for split, d in corpus.ds.items():
        docs_per_split[split] = set()
        for q, qid, texts, ids in zip(d["question"], d["query_id"], d["text"], d["document_id"]):
            query_ids.append(qid)
            n_rel.append(len(ids))
            if not (isinstance(q, str) and q.strip()):
                fail("empty question", qid)
            if not isinstance(texts, list):
                fail("text is not a list (SQuAD str bug)", qid)
                continue
            if len(texts) == 0:
                fail("query with no relevant docs", qid)
            if len(texts) != len(ids):
                fail("len(text) != len(document_id)", qid)
            for t, i in zip(texts, ids):
                docs_per_split[split].add(i)
                if not (isinstance(t, str) and t.strip()):
                    fail("empty document text", i)
                if id_to_text.setdefault(i, t) != t:
                    fail("same doc id with different text", i)
                if text_to_id.setdefault(t, i) != i:
                    fail("same text with different ids (not deduplicated)", i)

    dup_q = [q for q, c in Counter(query_ids).items() if c > 1]
    if dup_q:
        fail("duplicate query ids", dup_q[0])

    # 3. relevant_ids (for main.py)
    rel = getattr(corpus, "relevant_ids", None)
    if rel is None:
        fail("corpus.relevant_ids missing (reload bug)")
    else:
        if set(rel) != set(query_ids):
            fail("relevant_ids keys != query ids")
        unknown = {i for ids in rel.values() for i in ids} - set(id_to_text)
        if unknown:
            fail("relevant_ids point to unknown docs", next(iter(unknown)))

    # 4. Index built same as retrievers do it
    all_docs = corpus.all_documents
    flat_ids = [i for ids in all_docs["document_id"] for i in ids]
    if len(flat_ids) != len(set(flat_ids)):
        fail("all_documents has duplicate ids", f"{len(flat_ids)} rows, {len(set(flat_ids))} unique")
    index = DocumentDataset(all_docs).GetDocuments()
    if {d.GetId() for d in index} != set(id_to_text):
        fail("index ids != ids referenced by queries")
    short = [d for d in index if len(d.GetText().strip()) == 1]
    if short:
        fail("index docs of length == 1 (char-zip bug)", short[0].GetId())

    # 5. Stats
    doc_words = sorted(len(t.split()) for t in id_to_text.values())
    q_words = [len(q.split()) for d in corpus.ds.values() for q in d["question"]]
    splits = list(docs_per_split)
    overlap = {
        f"{a}&{b}": len(docs_per_split[a] & docs_per_split[b]) for i, a in enumerate(splits) for b in splits[i + 1 :]
    }
    stats = {
        "rows": rows,
        "unique docs": len(id_to_text),
        "index size": len(index),
        "rel docs/query (mean, max)": (round(statistics.mean(n_rel), 2), max(n_rel)),
        "doc words (median, p95, max)": (
            doc_words[len(doc_words) // 2],
            doc_words[int(0.95 * len(doc_words))],
            doc_words[-1],
        ),
        "query words (mean)": round(statistics.mean(q_words), 1),
        "docs shared across splits": overlap,
    }
    first = corpus.ds["train"][0]
    stats["example"] = f"{first['question'][:80]!r} -> {first['text'][0][:80]!r}"
    return report(name, problems, stats)


def report(name, problems, stats) -> bool:
    print(f"\n=== {name} ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    for kind, (count, example) in problems.items():
        print(f"  FAIL  {kind}  (x{count}, e.g. {example})")
    print(f"  {'OK' if not problems else 'FAILED'}")
    return not problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="retrieval_data")
    parser.add_argument("datasets", nargs="+", choices=list(EXPECTED_ROWS))
    args = parser.parse_args()
    ok = [verify(n, args.data_dir) for n in args.datasets]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
