import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from src.evaluation.metrics import Evaluate
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.data_utils import corpus
from src.retrievers.dpr import DPR
from src.retrievers.encoder_adapter import HFEncoderAdapter
from src.data_utils.query import Query

def build_queries(split) -> list[Query]:
    """
    Builds a list of Query objects from the given split of the corpus.
    """
    return [
        Query(
            text=split["question"][idx],
            id=split["query_id"][idx],
            relevant_document_ids=split["document_id"][idx]
        )
        for idx in range(split.num_rows)
    ]

# initialize corpus and encoder
corpus = corpus.Corpus(dataset_name="fiqa", base_dir="./retrieval_data")
val_queries = build_queries(corpus.val)
test_queries = build_queries(corpus.test)

encoder = HFEncoderAdapter(model_name="sentence-transformers/all-MiniLM-L6-v2", similarity="cosine", pooling="mean", max_length=256)

# build vector index and load it
index_dir = "outputs/indexes/fiqa_minilm"
batch_size = 64

t0 = time.perf_counter()

if os.path.exists(os.path.join(index_dir, "index.faiss")):
    print(f"Loading existing index from {index_dir}...")
    dpr = DPR(query_encoder=encoder, index_path=index_dir, batch_size=batch_size)
else:
    print(f"Building index from corpus and saving to {index_dir}...")
    dpr = DPR(query_encoder=encoder, documents=corpus.all_documents, batch_size=batch_size)
    dpr.SaveIndex(index_dir)

t1 = time.perf_counter()
print(f"Index loaded/built in {t1 - t0:.2f} seconds.")

# retrieve and evaluate on Val/Test
for k in [5, 10, 20]:
    print(f"\nRetrieving top-{k} results for Val queries...")
    t_val = time.perf_counter()
    relevancies_val = retrieveQueryAndGetRelevancies(dpr, val_queries, k=k)
    scores_val = Evaluate(relevancies_val, val_queries, k=k)
    print(f"Val results for top-{k}, scores: {scores_val}, time taken: {time.perf_counter() - t_val:.2f} seconds.")

    print(f"\nRetrieving top-{k} results for Test queries...")
    t_test = time.perf_counter()
    relevancies_test = retrieveQueryAndGetRelevancies(dpr, test_queries, k=k)
    scores_test = Evaluate(relevancies_test, test_queries, k=k)
    print(f"Test results for top-{k}, scores: {scores_test}, time taken: {time.perf_counter() - t_test:.2f} seconds.")

# export top-5 retrieved results for Val/Test queries to JSON for evaluation
sample_queries = val_queries[:5]
results = dpr.search_with_scores([q.text for q in sample_queries], k=5)

# prepare export results
export_results = []
for i, query in enumerate(sample_queries):
    result = {
        "query_id": query.id,
        "question": query.text,
        "relevant_document_ids": query.relevant_document_ids,
        "top_k": [
            {
                "doc_id": doc.GetId(),
                "score": score,
                "is_relevant": query.isDocumentRelevant(doc),
                "text_preview": doc.GetText()[:150]
            }
            for doc, score in results[i]
        ]
    }
    export_results.append(result)

# save to JSON
os.makedirs("outputs/dpr", exist_ok=True)
with open("outputs/dpr/export_results.json", "w", encoding="utf-8") as f:
    json.dump(export_results, f, indent=2, ensure_ascii=False)