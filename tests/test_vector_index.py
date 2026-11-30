import os
import tempfile

import numpy as np

from src.data_utils.document import Document
from src.retrievers.vector_index import FaissVectorIndex


def _make_toy_corpus(dim: int = 64):
    docs = [
        Document("Index funds track market benchmarks with low fees.", "doc0"),
        Document("Diversification reduces portfolio risk across asset classes.", "doc1"),
        Document("Compound interest grows savings exponentially over time.", "doc2"),
        Document("Bonds provide fixed income and lower volatility than stocks.", "doc3"),
        Document("Emergency funds should cover three to six months of expenses.", "doc4"),
    ]
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((len(docs), dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    metadata = {
        "model_name": "dummy",
        "dim": dim,
        "similarity": "cosine",
        "pooling": "mean",
        "max_length": 128,
        "checkpoint_path": None,
    }
    return docs, embs, metadata


def test_build_and_self_hit():
    docs, embs, metadata = _make_toy_corpus()

    vi = FaissVectorIndex()
    vi.build(docs, embs, metadata=metadata)

    assert vi.index is not None
    assert vi.index.ntotal == len(docs)
    assert vi.metadata["dim"] == 64
    assert vi.metadata["num_docs"] == len(docs)
    assert vi.metadata["model_name"] == "dummy"

    results = vi.search(embs, k=3)
    assert len(results) == len(docs), f"Expected {len(docs)} query results, got {len(results)}"

    for i, hits in enumerate(results):
        assert len(hits) == 3, f"Expected 3 hits, got {len(hits)}"
        top_doc, top_score = hits[0]
        assert top_doc.GetId() == docs[i].GetId(), f"Query {i} expected Top-1 {docs[i].GetId()}, got {top_doc.GetId()}"
        assert np.isclose(top_score, 1.0, atol=1e-5), f"Expected self-hit cosine score ~1.0, got {top_score}"

        scores = [score for _, score in hits]
        assert scores == sorted(scores, reverse=True), f"Scores are not sorted descending: {scores}"


def test_search_k_truncation_and_empty_queries():
    docs, embs, metadata = _make_toy_corpus()

    vi = FaissVectorIndex()
    vi.build(docs, embs, metadata=metadata)

    # k > num_docs should cleanly truncate to len(docs)
    results = vi.search(embs[:2], k=20)
    assert len(results) == 2
    assert len(results[0]) == len(docs), f"Expected {len(docs)} hits when k > num_docs, got {len(results[0])}"
    assert len(results[1]) == len(docs)

    # Empty query batch should return empty list
    empty_queries = np.empty((0, metadata["dim"]), dtype=np.float32)
    assert vi.search(empty_queries, k=3) == []


def test_save_and_load_roundtrip():
    docs, embs, metadata = _make_toy_corpus()

    vi = FaissVectorIndex()
    vi.build(docs, embs, metadata=metadata)
    before = vi.search(embs, k=3)

    with tempfile.TemporaryDirectory() as tmpdir:
        index_dir = os.path.join(tmpdir, "toy_index")
        vi.save(index_dir)

        for filename in ("index.faiss", "documents.json", "metadata.json"):
            assert os.path.exists(os.path.join(index_dir, filename)), f"Missing saved file: {filename}"

        loaded = FaissVectorIndex.load(index_dir, expected_metadata=metadata)
        assert loaded.metadata == vi.metadata
        assert len(loaded.documents) == len(vi.documents)

        after = loaded.search(embs, k=3)
        assert len(after) == len(before)
        for hits_before, hits_after in zip(before, after):
            assert len(hits_before) == len(hits_after)
            for (doc_b, score_b), (doc_a, score_a) in zip(hits_before, hits_after):
                assert doc_b.GetId() == doc_a.GetId()
                assert doc_b.GetText() == doc_a.GetText()
                assert np.isclose(score_b, score_a, atol=1e-6)


def test_load_metadata_mismatch_and_missing_dir():
    docs, embs, metadata = _make_toy_corpus()

    vi = FaissVectorIndex()
    vi.build(docs, embs, metadata=metadata)

    with tempfile.TemporaryDirectory() as tmpdir:
        index_dir = os.path.join(tmpdir, "toy_index")
        vi.save(index_dir)

        # Mismatched model_name should raise ValueError
        try:
            FaissVectorIndex.load(index_dir, expected_metadata={"model_name": "other-model"})
            assert False, "Expected ValueError for mismatched model_name"
        except ValueError:
            pass

        # Mismatched dim should raise ValueError
        try:
            FaissVectorIndex.load(index_dir, expected_metadata={"dim": 128})
            assert False, "Expected ValueError for mismatched dim"
        except ValueError:
            pass

        # Missing metadata key should raise ValueError
        try:
            FaissVectorIndex.load(index_dir, expected_metadata={"nonexistent_key": "abc"})
            assert False, "Expected ValueError for missing metadata key"
        except ValueError:
            pass

        # Non-existent directory should raise FileNotFoundError
        try:
            FaissVectorIndex.load(os.path.join(tmpdir, "does_not_exist"))
            assert False, "Expected FileNotFoundError for missing directory"
        except FileNotFoundError:
            pass


def test_unbuilt_and_invalid_inputs():
    docs, embs, metadata = _make_toy_corpus()
    empty_vi = FaissVectorIndex()

    # save() before build() should raise RuntimeError
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            empty_vi.save(os.path.join(tmpdir, "unbuilt"))
            assert False, "Expected RuntimeError when saving unbuilt index"
        except RuntimeError:
            pass

    # search() before build() should raise RuntimeError
    try:
        empty_vi.search(embs[:1], k=3)
        assert False, "Expected RuntimeError when searching unbuilt index"
    except RuntimeError:
        pass

    # build() with empty docs should raise ValueError
    try:
        empty_vi.build([], np.empty((0, 64), dtype=np.float32), metadata={})
        assert False, "Expected ValueError when building with empty documents"
    except ValueError:
        pass

    # build() with mismatched rows should raise ValueError
    try:
        empty_vi.build(docs, embs[:2], metadata=metadata)
        assert False, "Expected ValueError when embeddings row count != len(documents)"
    except ValueError:
        pass

    vi = FaissVectorIndex()
    vi.build(docs, embs, metadata=metadata)

    # search() with non-positive k should raise ValueError
    try:
        vi.search(embs[:1], k=0)
        assert False, "Expected ValueError for k <= 0"
    except ValueError:
        pass

    # search() with wrong query dimension should raise ValueError
    try:
        wrong_dim_queries = np.zeros((1, 32), dtype=np.float32)
        vi.search(wrong_dim_queries, k=3)
        assert False, "Expected ValueError for mismatched query dimension"
    except ValueError:
        pass


if __name__ == "__main__":
    test_build_and_self_hit()

    test_search_k_truncation_and_empty_queries()

    test_save_and_load_roundtrip()

    test_load_metadata_mismatch_and_missing_dir()

    test_unbuilt_and_invalid_inputs()

    print("All FaissVectorIndex tests passed!")
