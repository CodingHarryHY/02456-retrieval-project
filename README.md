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

```bash
./run.sh --steps 5-7    # train, evaluate, plot -> outputs/
```

### Dense Passage Retrieval (FAISS Vector Index)

```bash
python -m scripts.run_modernbert_dpr_fiqa --smoke \
  --query_ckpt <query_encoder.pt> --doc_ckpt <doc_encoder.pt>         # 20 passages, 5 queries

python -m scripts.run_modernbert_dpr_fiqa \
  --query_ckpt <query_encoder.pt> --doc_ckpt <doc_encoder.pt> \
  --index_dir outputs/indexes/fiqa_modernbert                         # full index + val/test metrics
```

The FAISS index is saved to `--index_dir` and reloaded on later runs. Add `--device cpu` if no GPU is available.


## Structure

```
run.sh       pipeline (steps 1–7)
jobs/        cluster job scripts
configs/     Hydra configs
scripts/     standalone DPR indexing and FiQA evaluation scripts
tests/       unit tests for encoder adapters, FAISS index, and DPR
src/         data, retrievers, training, evaluation, visualization
```