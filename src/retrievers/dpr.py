from src.data_utils.dataset import DocumentDataset
from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
from src.retrievers.encoder_adapter import BaseEncoderAdapter
from src.retrievers.vector_index import FaissVectorIndex


class DPR(Retriever):

    def __init__(self,
                 # cfg,
                 query_encoder: BaseEncoderAdapter,
                 doc_encoder: BaseEncoderAdapter | None = None,
                 documents = None,
                 index_path: str | None = None,
                 batch_size: int = 32) -> None:
        # self.cfg = cfg
        # self.__load_models()
        self.batch_size = batch_size

        # dual encoder setup: if doc_encoder is not provided, use query_encoder for both
        self.query_encoder = query_encoder
        self.doc_encoder = doc_encoder if doc_encoder is not None else query_encoder

        if self.query_encoder.dim != self.doc_encoder.dim or self.query_encoder.similarity != self.doc_encoder.similarity:
            raise ValueError("Query and document encoders must have the same dimension and similarity metric.")

        # load vector index if index_path is provided, else build index from documents
        if index_path is not None and len(index_path) > 0:
            self.vector_index = FaissVectorIndex.load(index_path, expected_metadata=self.doc_encoder.get_metadata())

        # build index from documents if provided
        else:
            if documents is None or len(documents) == 0:
                raise ValueError("Either index_path or documents must be provided to build the index.")

            docs = self._prepare_documents(documents)
            texts = [doc.GetText() for doc in docs]
            embeddings = self.doc_encoder.encode(texts, self.batch_size)

            self.vector_index = FaissVectorIndex()
            self.vector_index.build(docs, embeddings, metadata=self.doc_encoder.get_metadata())
    
    # def __load_models(self):
    #     # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
    #     query_encoder = TransformerEncoder(...)
    #     document_encoder = TransformerEncoder(...)
    #
    #     query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
    #     if self.cfg.model.get('query_encoder_weights_path', None):
    #         query_encoder.load_state_dict(query_weights_path)
    #
    #     document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
    #     if self.cfg.model.get('query_encoder_weights_path', None):
    #         document_encoder.load_state_dict(document_weights_path)

    def _prepare_documents(self, documents) -> list[Document]:
        """
        Prepares the documents for indexing by converting them to Document objects.
        """
        if (documents
                and isinstance(documents, list)
                and isinstance(documents[0], Document)):
            docs = list(documents)

        else:
            docs = DocumentDataset(documents).GetDocuments()

        return docs

    def search_with_scores(self,
                           queries: list[str],
                           k: int) -> list[list[tuple[Document, float]]]:
        """
        @param queries: The input text(s) to which relevant passages should be found.
        @param k: The number of relevant passages to retrieve for each input query.
        """
        if not queries:
            return []

        query_embeddings = self.query_encoder.encode(queries, batch_size=self.batch_size)
        return self.vector_index.search(query_embeddings, k)


    def SaveIndex(self, index_path: str):
        """
        @param index_path: The path to save the pre-computed index.
        """
        self.vector_index.save(index_path)

    def Lookup(self,
               queries: list[str],
               k: int) -> list[list[Document]]:
        """
        @param queries: The input text(s) to which relevant passages should be found.
        @param k: The number of relevant passages to retrieve for each input query.
        """
        results = self.search_with_scores(queries, k)
        return [[doc for doc, _ in query_results] for query_results in results]


    def CalculateScores(self, query: str):
        raise NotImplementedError("DPR uses FAISS Top-K search via Lookup() / search_with_scores().")