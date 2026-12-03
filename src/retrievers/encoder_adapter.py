import hashlib
from abc import ABC, abstractmethod
from transformers import AutoModel, AutoTokenizer, AutoConfig

import numpy as np
import torch


class BaseEncoderAdapter(ABC):
    """
    Base class for encoder adapters
    """

    def __init__(
        self, model_name: str, similarity: str, pooling: str, max_length: int, checkpoint_path: str | None = None
    ) -> None:
        if similarity not in ("cosine", "dot"):
            raise ValueError(f"Unsupported similarity: {similarity!r}. Supported values are 'cosine' and 'dot'.")

        if pooling not in ("cls", "mean", "max"):
            raise ValueError(f"Unsupported pooling: {pooling!r}. Supported values are 'cls', 'mean', and 'max'.")
        self.model_name = model_name
        self.similarity = similarity
        self.pooling = pooling
        self.max_length = max_length
        self.checkpoint_path = checkpoint_path

    @property
    @abstractmethod
    def dim(self) -> int:
        """returns the dimension of the embeddings"""
        pass

    @abstractmethod
    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Encodes a list of texts into embeddings"""
        pass

    def _maybe_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalizes the embeddings if the similarity metric is cosine
        """
        if self.similarity == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.clip(norms, a_min=1e-12, a_max=None)
            return (embeddings / norms).astype(np.float32)
        else:
            return embeddings.astype(np.float32)

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        last_hidden_state: (B, L, D)
        attention_mask: (B, L)

        goal: to pool the last_hidden_state into a single vector per batch item, using the attention_mask to ignore padding tokens
        """

        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]

        elif self.pooling == "mean":
            # multiply the last_hidden_state by the attention_mask to ignore padding tokens
            mask = attention_mask.unsqueeze(-1).float()
            last_hidden_state = last_hidden_state * mask

            # sum up the number of actual tokens of each text
            counts = mask.sum(dim=1).clamp(min=1e-9)

            # divide the sum of the last_hidden_state by the number of actual tokens to get the mean
            return last_hidden_state.sum(dim=1) / counts

        elif self.pooling == "max":
            # increase the dimension of the attention_mask to match the last_hidden_state
            mask = attention_mask.unsqueeze(-1)

            # set the padding tokens to a very small value so that they don't affect the max pooling
            masked = last_hidden_state.masked_fill(mask == 0, -1e9)

            # take the max of the last_hidden_state along the sequence dimension
            return masked.max(dim=1).values

        else:
            raise ValueError(f"Unsupported pooling: {self.pooling!r}. Supported values are 'cls', 'mean', and 'max'.")

    def get_metadata(self) -> dict:
        """

        returns a dictionary of metadata about the encoder dapter
        """
        return {
            "model_name": self.model_name,
            "dim": self.dim,
            "similarity": self.similarity,
            "pooling": self.pooling,
            "max_length": self.max_length,
            "checkpoint_path": self.checkpoint_path,
        }


class DummyEncoderAdapter(BaseEncoderAdapter):
    """
    a dummy encoder adapter that returns random embeddings for testing purposes
    """

    def __init__(
        self,
        dim: int = 64,
        model_name: str = "dummy",
        similarity: str = "cosine",
        pooling: str = "mean",
        max_length: int = 128,
        checkpoint_path: str | None = None,
    ) -> None:
        super().__init__(model_name, similarity, pooling, max_length, checkpoint_path)
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Encodes a list of texts into embeddings
        """
        if texts is None or len(texts) == 0:
            return np.empty((0, self.dim), dtype=np.float32)

        # generate a deterministic random dim dimensional embedding for each text
        # for each same text, the embedding will be the same no matter how many times it is called and which process it is called from
        # the embedding is different for different texts
        vectors = []
        for text in texts:
            seed = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim, dtype=np.float32)
            vectors.append(vec)

        # concatenate vectors into a shape is (len(texts), dim), dtype is np.float32 ndarray
        embeddings = np.stack(vectors, axis=0).astype(np.float32)
        return self._maybe_normalize(embeddings)


class HFEncoderAdapter(BaseEncoderAdapter):
    """
    a huggingface encoder adapter that uses a huggingface model(sentence-transformers/all-MiniLM-L6-v2) to encode texts
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity: str = "cosine",
        pooling: str = "mean",
        max_length: int = 256,
        checkpoint_path: str | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(model_name, similarity, pooling, max_length, checkpoint_path)

        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # load the tokenizer from huggingface
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="outputs/hf_cache")

        if checkpoint_path:
            config = AutoConfig.from_pretrained(model_name, cache_dir="outputs/hf_cache")
            self.model = AutoModel.from_config(config)

            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            else:
                state_dict = ckpt

            self.model.load_state_dict(state_dict)
        else:
            # load the model from huggingface
            self.model = AutoModel.from_pretrained(model_name, cache_dir="outputs/hf_cache")

        # move model to target device and switch to inference mode (disable dropout)
        self.model.to(self.device)
        self.model.eval()

        self._dim = self.model.config.hidden_size

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        encodes a list of texts into embeddings
        """

        if texts is None or len(texts) == 0:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]

                # tokenize the batch of texts
                # dict with keys: input_ids, attention_mask
                encoded_input = self.tokenizer(
                    batch_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )

                # move the input tensors to the target device
                encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}

                # forward pass through the model
                model_output = self.model(**encoded_input)

                # pool the output to get a single vector per text
                pooled_output = self._pool(model_output.last_hidden_state, encoded_input["attention_mask"])

                # convert to numpy and append to vectors
                vectors.append(pooled_output.cpu().numpy())

                # processing progress
                if (i // batch_size) % 20 == 0:
                    print(f"    Encoding progress: {min(i + batch_size, len(texts))}/{len(texts)}")

        # concatenate vectors into a shape is (len(texts), dim), dtype is np.float32 ndarray
        embeddings = np.vstack(vectors).astype(np.float32)
        return self._maybe_normalize(embeddings)


class CustomTorchEncoderAdapter(BaseEncoderAdapter):
    """
    a custom torch encoder adapter that uses a custom torch model to encode texts
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        dim: int,
        model_name: str = "custom-dpr",
        similarity: str = "dot",
        pooling: str = "mean",
        max_length: int = 256,
        checkpoint_path: str | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(model_name, similarity, pooling, max_length, checkpoint_path)
        self.model = model
        self.tokenizer = tokenizer
        self._dim = dim

        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            else:
                state_dict = ckpt

            self.model.load_state_dict(state_dict)

        # move model to target device and switch to inference mode (disable dropout)
        self.model.to(self.device)
        self.model.eval()

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        encodes a list of texts into embeddings
        """

        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]

                # tokenize the batch of texts
                encoded_input = self.tokenizer(
                    batch_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )

                # move the input tensors to the target device
                encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}

                # forward pass through the model
                model_output = self.model(encoded_input["input_ids"], encoded_input["attention_mask"])

                # pool the output to get a single vector per text
                if model_output.ndim == 2:
                    pooled_output = model_output
                elif model_output.ndim == 3:
                    pooled_output = self._pool(model_output, encoded_input["attention_mask"])
                else:
                    raise ValueError(f"Expected 2D or 3D model output, got shape: {tuple(model_output.shape)}")

                # convert to numpy and append to vectors
                vectors.append(pooled_output.cpu().numpy())

        # concatenate vectors into a shape is (len(texts), dim), dtype is np.float32 ndarray
        embeddings = np.vstack(vectors).astype(np.float32)
        return self._maybe_normalize(embeddings)


class TransformerEncoderAdapter(BaseEncoderAdapter):
    """
    Wraps src.retrievers.models.encoder.TransformerEncoder (local pinned ModernBERT, config/model/encoder.yaml)
    so DPR / FAISS can use it. kind: 'query' or 'doc', selects the max length.
    """

    def __init__(self, encoder, kind: str, similarity: str = "cosine", checkpoint_path: str | None = None) -> None:
        m = encoder.cfg.model
        max_length = m.query_max_len if kind == "query" else m.doc_max_len
        super().__init__(m.hf_repo, similarity, m.pooling_type, max_length, checkpoint_path)
        self.encoder = encoder
        self.kind = kind

    @property
    def dim(self) -> int:
        return self.encoder.model.config.hidden_size

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self._maybe_normalize(self.encoder.encode(texts, self.kind, batch_size).numpy())
