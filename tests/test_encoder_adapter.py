import numpy as np

from src.retrievers.encoder_adapter import HFEncoderAdapter
from src.retrievers.encoder_adapter import DummyEncoderAdapter


def test_dummy_basic():
    # Use default arguments: dim=64, model_name="dummy", similarity="cosine", pooling="mean", max_length=128
    enc = DummyEncoderAdapter()
    texts = ["apple", "banana", "apple"]
    vecs = enc.encode(texts)

    # Check shape and dtype expected by FAISS
    assert vecs.shape == (3, 64), f"Expected shape (3, 64), got {vecs.shape}"
    assert vecs.dtype == np.float32, f"Expected dtype float32, got {vecs.dtype}"

    # Check metadata contract fields
    meta = enc.get_metadata()
    assert meta["dim"] == 64
    assert meta["similarity"] == "cosine"
    assert meta["pooling"] == "mean"
    assert meta["model_name"] == "dummy"
    assert meta["max_length"] == 128
    assert meta["checkpoint_path"] is None


def test_dummy_determinism():
    enc1 = DummyEncoderAdapter()
    enc2 = DummyEncoderAdapter()

    vecs1 = enc1.encode(["apple", "banana", "apple"])
    vecs2 = enc2.encode(["apple"])

    # Same text within one call should yield identical embeddings
    assert np.allclose(vecs1[0], vecs1[2]), "Same text in one call produced different embeddings"
    # Same text across different instances should yield identical embeddings
    assert np.allclose(vecs1[0], vecs2[0]), "Same text across instances produced different embeddings"
    # Different texts should yield distinct embeddings
    assert not np.allclose(vecs1[0], vecs1[1]), "Different texts produced identical embeddings"


def test_dummy_normalization():
    texts = ["apple", "banana"]

    # cosine mode should L2-normalize each row vector to unit length (~1.0)
    enc_cos = DummyEncoderAdapter(similarity="cosine")
    vecs_cos = enc_cos.encode(texts)
    norms_cos = np.linalg.norm(vecs_cos, axis=1)
    assert np.allclose(norms_cos, 1.0, atol=1e-5), f"Expected unit norms for cosine, got {norms_cos}"

    # dot mode should NOT normalize vectors
    enc_dot = DummyEncoderAdapter(similarity="dot")
    vecs_dot = enc_dot.encode(texts)
    norms_dot = np.linalg.norm(vecs_dot, axis=1)
    assert not np.allclose(norms_dot, 1.0, atol=1e-3), f"Expected unnormalized vectors for dot, got {norms_dot}"


def test_dummy_empty():
    enc = DummyEncoderAdapter(dim=64)

    for empty_input in ([], None):
        vecs = enc.encode(empty_input)
        assert vecs.shape == (0, 64), f"Expected shape (0, 64), got {vecs.shape}"
        assert vecs.dtype == np.float32, f"Expected dtype float32, got {vecs.dtype}"


def test_invalid_params():
    # Invalid similarity metric should raise ValueError
    try:
        DummyEncoderAdapter(similarity="cos")
        assert False, "Expected ValueError for invalid similarity 'cos', but no error was raised."
    except ValueError:
        pass

    # Invalid pooling method should raise ValueError
    try:
        DummyEncoderAdapter(pooling="avg")
        assert False, "Expected ValueError for invalid pooling 'avg', but no error was raised."
    except ValueError:
        pass


def test_hf_encoder():

    texts = [
        "How to invest in index funds for retirement?",
        "Best strategies for buying ETFs and long-term stock market investing.",
        "How to bake a chocolate cake at home?"
    ]

    for pooling in ["mean", "cls", "max"]:
        enc = HFEncoderAdapter(pooling=pooling)
        vecs = enc.encode(texts, batch_size=2)

        assert vecs.shape == (3, enc.dim) and vecs.dtype == np.float32, f"Expected shape (3, enc.dim), got {vecs.shape}"
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5), f"Expected unit norm for vectors, got {np.linalg.norm(vecs)}"

        similarity_related = float(vecs[0] @ vecs[1])
        similarity_unrelated = float(vecs[0] @ vecs[2])

        print(f"[{pooling}] device={enc.device}, dim={enc.dim}, related={similarity_related:.4f}, unrelated={similarity_unrelated:.4f}")
        assert similarity_related > similarity_unrelated, "semantic sanity check failed!"


if __name__ == "__main__":
    test_dummy_basic()

    test_dummy_determinism()

    test_dummy_normalization()

    test_dummy_empty()

    test_invalid_params()

    print("All DummyEncoderAdapter tests passed!")

    test_hf_encoder()

    print("HFEncoderAdapter all passed!")