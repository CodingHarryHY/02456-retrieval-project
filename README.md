<div align="center">
<h1>DTU 02456 Retrieval Project</h1>
Qingzhe Cai (S260129) · Artem Fedorchenko (S262247) · Yu Han (S252703) · Junbo Xia (S260503)
<br><br>
<a href="assets/attention_q87600.pdf"><img src="assets/attention_q87600.png" width="700"></a>
</div>


## Setup

```bash
./run.sh --steps 1-4    # environment (uv or pip), datasets, ModernBERT weights
```

## Reproduce

To inspect a single retrieval on the locally prepared FiQA data, run these from
the project root with the project environment active:

```bash
python demo_retrieval.py --query-index 0
python demo_retrieval.py --query-index 1
```

Both commands use the same pool: all passages from the first 10 rows of
`retrieval_data/fiqa/train`. Choose an index from 0 to 9, or increase
`--pool-queries` to inspect later rows. Each passage scores one point per
distinct lowercase word or number shared with the question; ties are ordered by
passage ID as a string. The script prints candidate examples, the top three,
and the rank of the first passage marked relevant by FiQA. This small pool
checks the data and retrieval flow; it does not measure full-corpus performance.

To run the full pipeline (training, evaluation, and plotting):

```bash
./run.sh --steps 5-7    # train, evaluate, plot -> outputs/
```

### Dense Passage Retrieval (FAISS Vector Index)

Ensure `faiss-cpu` is installed in the active environment (`pip install faiss-cpu`). Given trained ModernBERT dual-encoder checkpoints (`query_encoder.pt` and `doc_encoder.pt`), you can run a quick smoke check (20 passages, 5 validation queries) or full FiQA indexing and evaluation:

```bash
# Quick smoke check (does not save or overwrite full index)
python -m scripts.run_modernbert_dpr_fiqa --smoke \
  --query_ckpt <path/to/query_encoder.pt> \
  --doc_ckpt <path/to/doc_encoder.pt>

# Full FiQA indexing (17,110 passages) and Val/Test evaluation (k=5, 10, 20)
python -m scripts.run_modernbert_dpr_fiqa --batch_size 16 \
  --query_ckpt <path/to/query_encoder.pt> \
  --doc_ckpt <path/to/doc_encoder.pt> \
  --index_dir outputs/indexes/fiqa_modernbert
```

The first full run encodes all passages, saves the FAISS index (`index.faiss`, `documents.json`, and `metadata.json`) under `--index_dir`, reports Precision@k / Recall@k / MRR@k on FiQA validation and test splits, and exports top-5 sample predictions to `outputs/dpr/`. Subsequent runs verify metadata and reload the persisted index directly without re-encoding documents. Pass `--device cpu` if GPU/MPS is unavailable.

## Structure

```
run.sh       pipeline (steps 1–7)
jobs/        cluster job scripts
configs/     Hydra configs
scripts/     standalone DPR indexing and FiQA evaluation scripts
tests/       unit tests for encoder adapters, FAISS index, and DPR
src/         data, retrievers, training, evaluation, visualization
```