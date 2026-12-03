import os

# Must be set before importing torch/faiss to avoid macOS OpenMP duplicate library abort
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time

from src.data_utils.corpus import Corpus
from src.data_utils.dataset import DocumentDataset
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.retrievers.dpr import DPR
from src.retrievers.encoder_adapter import HFEncoderAdapter
from src.retrievers.utils import retrieveQueryAndGetRelevancies

MODEL_NAME = "answerdotai/ModernBERT-base"
DEFAULT_QUERY_CKPT = "outputs/checkpoints/query_encoder_ep3.pt"
DEFAULT_DOC_CKPT = "outputs/checkpoints/doc_encoder_ep3.pt"
DEFAULT_INDEX_DIR = "outputs/indexes/fiqa_modernbert_ep3"
DEFAULT_SAMPLES_PATH = "outputs/dpr/fiqa_modernbert_ep3_samples.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-domain FiQA retrieval evaluation using teammate's SQuAD-trained ModernBERT DPR."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick sanity check on 20 documents and 5 val queries (does not save or overwrite full index).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for encoding documents and queries (default: 16 for ModernBERT-base).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device ('mps', 'cuda', or 'cpu'). Defaults to auto-detection.",
    )
    parser.add_argument("--query_ckpt", type=str, default=DEFAULT_QUERY_CKPT, help="Path to query encoder .pt weights.")
    parser.add_argument("--doc_ckpt", type=str, default=DEFAULT_DOC_CKPT, help="Path to document encoder .pt weights.")
    parser.add_argument("--index_dir", type=str, default=DEFAULT_INDEX_DIR, help="Directory to save/load FAISS index.")
    return parser.parse_args()


def build_queries(split) -> list[Query]:
    """Convert a HuggingFace dataset split into a list of Query objects."""
    return [
        Query(
            text=split["question"][idx],
            id=split["query_id"][idx],
            relevant_document_ids=split["document_id"][idx],
        )
        for idx in range(split.num_rows)
    ]


def export_sample_results(dpr: DPR, sample_queries: list[Query], output_path: str, top_k: int = 5) -> None:
    """Save top-k retrieved passages with scores for qualitative case study."""
    retrieved_results = dpr.search_with_scores([q.getQuery() for q in sample_queries], k=top_k)

    export_records = []
    for query, query_hits in zip(sample_queries, retrieved_results):
        export_records.append(
            {
                "query_id": query.id,
                "question": query.getQuery(),
                "relevant_document_ids": query.relevant_document_ids,
                "top_k": [
                    {
                        "doc_id": doc.GetId(),
                        "score": score,
                        "is_relevant": query.isDocumentRelevant(doc),
                        "text_preview": doc.GetText()[:150],
                    }
                    for doc, score in query_hits
                ],
            }
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(export_records)} sample retrieval results to {output_path}")


def main() -> None:
    args = parse_args()

    # 1. Load local FiQA corpus and prepare Val/Test queries
    fiqa_corpus = Corpus(dataset_name="fiqa", base_dir="./retrieval_data")
    val_queries = build_queries(fiqa_corpus.val)
    test_queries = build_queries(fiqa_corpus.test)

    # 2. Initialize dual encoders following teammate's DPR training contract:
    #    - Backbone: answerdotai/ModernBERT-base
    #    - Independent Query/Doc checkpoints (.pt state_dict)
    #    - Similarity: dot product (no L2 normalization), Pooling: mean
    #    - Max length: 64 for queries, 512 for documents
    print("Loading ModernBERT dual encoders from local checkpoints...")
    t_load = time.perf_counter()
    query_encoder = HFEncoderAdapter(
        model_name=MODEL_NAME,
        similarity="cosine",
        pooling="mean",
        max_length=64,
        checkpoint_path=args.query_ckpt,
        device=args.device,
    )
    doc_encoder = HFEncoderAdapter(
        model_name=MODEL_NAME,
        similarity="cosine",
        pooling="mean",
        max_length=512,
        checkpoint_path=args.doc_ckpt,
        device=args.device,
    )
    print(
        f"Encoders ready in {time.perf_counter() - t_load:.2f}s "
        f"(device={query_encoder.device}, dim={query_encoder.dim}, similarity={query_encoder.similarity})."
    )

    # 3. Smoke-test mode: fast verification on 20 documents + 5 queries
    if args.smoke:
        print("\n[SMOKE MODE] Testing on 20 documents and 5 val queries...")
        smoke_docs = DocumentDataset(fiqa_corpus.all_documents).GetDocuments()[:20]
        smoke_queries = val_queries[:5]

        t0 = time.perf_counter()
        dpr = DPR(
            query_encoder=query_encoder,
            doc_encoder=doc_encoder,
            documents=smoke_docs,
            batch_size=args.batch_size,
        )
        print(f"[SMOKE MODE] Built 20-doc index in {time.perf_counter() - t0:.2f}s.")

        smoke_hits = dpr.search_with_scores([q.getQuery() for q in smoke_queries], k=3)
        for q, hits in zip(smoke_queries, smoke_hits):
            top1_doc, top1_score = hits[0]
            print(f"  Query {q.id}: top1={top1_doc.GetId()} (dot_score={top1_score:.4f})")
        print("[SMOKE MODE] PASSED! You can now run without --smoke for full FiQA evaluation.")
        return

    # 4. Full FiQA mode: load existing FAISS index if available, otherwise encode all 17,110 docs
    t0 = time.perf_counter()
    index_file = os.path.join(args.index_dir, "index.faiss")
    if os.path.exists(index_file):
        print(f"\nFound existing index at {args.index_dir}, loading directly...")
        dpr = DPR(
            query_encoder=query_encoder,
            doc_encoder=doc_encoder,
            index_path=args.index_dir,
            batch_size=args.batch_size,
        )
    else:
        print(f"\nBuilding full FiQA index (batch_size={args.batch_size}) and saving to {args.index_dir}...")
        dpr = DPR(
            query_encoder=query_encoder,
            doc_encoder=doc_encoder,
            documents=fiqa_corpus.all_documents,
            batch_size=args.batch_size,
        )
        dpr.SaveIndex(args.index_dir)
    print(f"Index ready in {time.perf_counter() - t0:.2f}s.")

    # 5. Evaluate on FiQA Validation and Test splits across k = 5, 10, 20
    for top_k in [5, 10, 20]:
        t_val = time.perf_counter()
        val_relevancies = retrieveQueryAndGetRelevancies(dpr, val_queries, k=top_k)
        val_scores = Evaluate(val_relevancies, val_queries, k=top_k)
        print(f"\n[Val  | top-{top_k:2d}] scores={val_scores} (time={time.perf_counter() - t_val:.2f}s)")

        t_test = time.perf_counter()
        test_relevancies = retrieveQueryAndGetRelevancies(dpr, test_queries, k=top_k)
        test_scores = Evaluate(test_relevancies, test_queries, k=top_k)
        print(f"[Test | top-{top_k:2d}] scores={test_scores} (time={time.perf_counter() - t_test:.2f}s)")

    # 6. Export top-5 retrieval samples for qualitative comparison with MiniLM
    export_sample_results(dpr, val_queries[:5], output_path=DEFAULT_SAMPLES_PATH, top_k=5)


if __name__ == "__main__":
    main()
