import json
import os

import faiss
import numpy as np

from src.data_utils.document import Document


class FaissVectorIndex:

    def __init__(self,
                 index: faiss.IndexFlatIP | None = None,
                 documents: list[Document] | None = None,
                 metadata: dict | None = None):
        self.index = index
        self.documents = list(documents) if documents is not None else []
        self.metadata = dict(metadata) if metadata is not None else {}

    def build(self,
              documents: list[Document],
              embeddings: np.ndarray,
              metadata: dict) -> None:
        """
        Builds the FASISS index from the given documents and embeddings
        """
        if documents is None or len(documents) == 0:
            raise ValueError("No documents provided!")

        if embeddings is None or embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
            raise ValueError("Embeddings must be a 2D array with the same number of rows as documents!")

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        # create a FAISS index for inner product similarity search
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.documents = list(documents)
        self.metadata = {
            **metadata,
            "dim": int(dim),
            "num_docs": len(documents)
        }


    def save(self, index_dir: str) -> None:
        """
        Saves the index to the given directory.
        There will be 3 files in the directory: index.faiss, documents.json, metadata.json
        """
        if index_dir is None:
            raise RuntimeError("Index directory cannot be None!")

        if self.index is None:
            raise RuntimeError("Index has not been built yet!")

        os.makedirs(index_dir, exist_ok=True)

        # write 3 files
        faiss.write_index(self.index, os.path.join(index_dir, "index.faiss"))

        doc_jsons = []
        for doc in self.documents:
            doc_json = {
                "id": doc.GetId(),
                "text": doc.GetText()
            }
            doc_jsons.append(doc_json)
        with open(os.path.join(index_dir, "documents.json"), "w", encoding="utf-8") as f:
            json.dump(doc_jsons, f, ensure_ascii=False)
        # json.dump(doc_jsons, open(os.path.join(index_dir, "documents.json"), "w"), ensure_ascii=False)

        with open(os.path.join(index_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        # json.dump(self.metadata, open(os.path.join(index_dir, "metadata.json"), "w"), indent=2, encoding="utf-8", ensure_ascii=False)


    def search(self,
               query_embeddings: np.ndarray,
               k: int) -> list[list[tuple[Document, float]]]:
        """
        Searches the Top-k most relevant documents for given query embeddings and returns a list of tuples of (Document, score) for each query embedding
        """
        if self.index is None:
            raise RuntimeError("No index provided!")

        if k <= 0:
            raise ValueError("k must be a positive integer!")

        if query_embeddings.shape[0] == 0:
            return []

        if query_embeddings.ndim != 2 or query_embeddings.shape[1] != self.index.d:
            raise ValueError(f"Query embeddings must be a 2D array with the same number of columns as the index dimension ({self.index.d})!")

        # retrieve the top-k most relevant documents for each query embedding
        query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        actual_k = min(k, len(self.documents))
        scores, indices = self.index.search(query_embeddings, actual_k)

        # iterate over the query embeddings and retrieve the corresponding documents and scores
        # for each query embedding, iterate over zip(row_indices, row_scores) and retrieve the corresponding document and score)
        results = []
        for row_indices, row_scores in zip(indices, scores):
            query_results = []
            for idx, score in zip(row_indices, row_scores):
                if idx < 0:
                    continue
                query_results.append((self.documents[int(idx)], float(score)))

            # append current query results to the final results list
            results.append(query_results)

        return results



    @classmethod
    def load(cls,
             index_dir: str,
             expected_metadata: dict | None = None) -> "FaissVectorIndex":
        """
        Loads the index from the given directory.
        If expected_metadata is provided, it will be checked against the metadata of the loaded index.
        """

        if not os.path.exists(index_dir):
            raise FileNotFoundError(f"Index directory {index_dir} does not exist!")

        # check if the 3 files exist
        index_file = os.path.join(index_dir, "index.faiss")
        documents_file = os.path.join(index_dir, "documents.json")
        metadata_file = os.path.join(index_dir, "metadata.json")
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"Index file {index_file} does not exist!")
        if not os.path.exists(documents_file):
            raise FileNotFoundError(f"Documents file {documents_file} does not exist!")
        if not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Metadata file {metadata_file} does not exist!")

        # load the index, documents and metadata
        index = faiss.read_index(index_file)

        with open(documents_file, "r", encoding="utf-8") as f:
            documents_json = json.load(f)
        documents = [Document(doc["text"], doc["id"]) for doc in documents_json]

        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # check internal consistency of the loaded index
        if not index.ntotal == len(documents) == metadata["num_docs"]:
            raise ValueError(f"Loaded index is inconsistent! Index ntotal: {index.ntotal}, Number of documents: {len(documents)}, Metadata num_docs: {metadata['num_docs']}")
        if not index.d == metadata["dim"]:
            raise ValueError(f"Loaded index is inconsistent! Index dimension: {index.d}, Metadata dim: {metadata['dim']}")

        # check if the metadata matches the expected metadata
        if expected_metadata is not None:
            for key, value in expected_metadata.items():
                if key not in metadata:
                    raise ValueError(f"Metadata key {key} not found in loaded metadata!")
                if metadata[key] != value:
                    raise ValueError(f"Metadata value for key {key} does not match expected value! Expected: {value}, Got: {metadata[key]}")

        return cls(index=index, documents=documents, metadata=metadata)