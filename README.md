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

## Structure

```
run.sh       pipeline (steps 1–7)
jobs/        cluster job scripts
configs/     Hydra configs
src/         data, retrievers, training, evaluation, visualization
```