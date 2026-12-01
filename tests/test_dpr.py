import tempfile
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from src.data_utils.document import Document
from src.data_utils.query import Query
from src.retrievers.base_retriever import Retriever
from src.retrievers.encoder_adapter import DummyEncoderAdapter
from src.retrievers.dpr import DPR
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

enc = DummyEncoderAdapter(dim=64, similarity='cosine')

# 1. simulate corpus.all_documents
raw_docs = [
    {'text': ['ETF investing guide', 'Mortgage rate basics'], 'document_id': ['doc0', 'doc1']},
    {'text': ['Retirement 401k plan', 'Credit score tips'], 'document_id': ['doc2', 'doc3']},
]
dpr = DPR(query_encoder=enc, documents=raw_docs, batch_size=2)
assert isinstance(dpr, Retriever)

# 2. save index -> load index -> compare results
queries_text = ['ETF investing guide', 'Credit score tips']
res_before = dpr.search_with_scores(queries_text, k=3)

with tempfile.TemporaryDirectory() as tmpdir:
    dpr.SaveIndex(tmpdir)
    dpr_loaded = DPR(query_encoder=enc, index_path=tmpdir, batch_size=2)
    res_after = dpr_loaded.search_with_scores(queries_text, k=3)
    for r1, r2 in zip(res_before, res_after):
        assert [(d.GetId(), round(s, 5)) for d, s in r1] == [(d.GetId(), round(s, 5)) for d, s in r2]

    # 3. coordinate evaluation
    eval_queries = [
        Query('ETF investing guide', id='q0', relevant_document_ids=['doc0']),
        Query('Credit score tips', id='q1', relevant_document_ids=['doc3']),
    ]
    relevancies = retrieveQueryAndGetRelevancies(dpr_loaded, eval_queries, k=3)
    scores = Evaluate(relevancies, eval_queries, k=3)
    print('Toy eval scores:', scores)
    assert scores['recall@3'] == 1.0

# 4. test mismatched encoder interception
enc_bad = DummyEncoderAdapter(dim=32, similarity='cosine')
try:
    DPR(query_encoder=enc, doc_encoder=enc_bad, documents=[Document('a', 'd0')])
    assert False, 'Expected ValueError for mismatched encoders'
except ValueError:
    pass

print('DPR ALL PASSED!')