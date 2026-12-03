"""Report figures. Usage: python -m src.visualization.figures dataset=fiqa"""

import json
import os

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from src.data_utils.corpus import Corpus  # noqa: E402
from src.retrievers.utils import (  # noqa: E402
    SPECIAL_TOKENS,
    clean_tokens,
    head_entropy,
    layer_labels,
    plot_token_importance,
    token_importance,
)
from src.training.data import corpus_documents, make_splits, to_queries  # noqa: E402
from src.training.encoders import load_encoders, resolve_device  # noqa: E402

METHOD_COLORS = {
    "tf_idf": "#257de0",
    "bm25": "#f47230",
    "dpr_pretrained": "#00b894",
    "dpr_ft_fiqa": "#f2a600",
    "dpr_ft_squad": "#ee7fac",
}
METHOD_LABELS = {
    "tf_idf": "TF-IDF",
    "bm25": "BM25",
    "dpr_pretrained": "ModernBERT (pretrained)",
    "dpr_ft_fiqa": "DPR fine-tuned on FiQA",
    "dpr_ft_squad": "DPR fine-tuned on SQuAD",
}
RUN_COLORS = {"fiqa": "#257de0", "squad": "#f47230"}
INK, GRID = "#333333", "#e5e5e5"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)


def _save(fig, path: str):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def _load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def training_curves(cfg):
    """Left: training loss per logged step. Right: validation metric per epoch (epoch 0 = pretrained)."""
    runs = {name: _load(os.path.join(d, "history.json")) for name, d in cfg.train_runs.items()}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        return
    metric = "mrr@10"
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(7, 2.6))
    for name, h in runs.items():
        color = RUN_COLORS.get(name, INK)
        ax_loss.plot([s["step"] for s in h["steps"]], [s["loss"] for s in h["steps"]], color=color, label=name)
        epochs = [e["epoch"] for e in h["epochs"]]
        ax_val.plot(epochs, [e[metric] for e in h["epochs"]], color=color, marker="o", markersize=4, label=name)
        ax_val.annotate(
            f"{h['epochs'][-1][metric]:.3f}",
            (epochs[-1], h["epochs"][-1][metric]),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=8,
            color=INK,
        )
    ax_loss.set(xlabel="step", ylabel="contrastive loss", title="Training loss")
    ax_val.set(xlabel="epoch (0 = pretrained)", ylabel=f"validation {metric.upper()}", title="Validation retrieval")
    ax_val.set_xticks(epochs)
    ax_loss.legend(title="trained on")
    _save(fig, os.path.join(cfg.figures_dir, "training_curves.pdf"))


def results_figures(cfg):
    metrics = _load(os.path.join(cfg.results_dir, "metrics.json"))
    if not metrics:
        return
    methods = [m for m in METHOD_COLORS if m in metrics] + [m for m in metrics if m not in METHOD_COLORS]
    ks = sorted({int(k.split("@")[1]) for k in metrics[methods[0]] if k.startswith("recall@")})

    # Recall@k against k, one line per method
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for m in methods:
        ys = [metrics[m][f"recall@{k}"] for k in ks]
        ax.plot(ks, ys, color=METHOD_COLORS.get(m, INK), marker="o", markersize=4, label=METHOD_LABELS.get(m, m))
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set(
        xlabel="k", ylabel="Recall@k", title=f"{cfg.dataset.name.upper()} {metrics[methods[0]]['split']}", ylim=(0, 1)
    )
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, os.path.join(cfg.figures_dir, "recall_at_k.pdf"))

    # One panel per metric at k=10, value printed on every bar
    panel = ["recall@10", "mrr@10"]
    fig, axes = plt.subplots(1, len(panel), figsize=(3.2 * len(panel), 2.6), sharey=True)
    for ax, key in zip(axes, panel):
        vals = [metrics[m][key] for m in methods]
        bars = ax.bar(
            range(len(methods)),
            vals,
            color=[METHOD_COLORS.get(m, INK) for m in methods],
            width=0.7,
            edgecolor="white",
            linewidth=1,
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, color=INK)
        ax.set_xticks(
            range(len(methods)), [METHOD_LABELS.get(m, m) for m in methods], rotation=30, ha="right", fontsize=7
        )
        ax.set_title(key.replace("mrr", "MRR").replace("recall", "Recall"))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, min(1, max(metrics[m][k] for m in methods for k in panel) * 1.2))
    _save(fig, os.path.join(cfg.figures_dir, "metrics_at_10.pdf"))

    # Table data
    cols = [
        f"{m}@{k}" for m in ("precision", "recall", "mrr") for k in (5, 10, 20) if f"{m}@{k}" in metrics[methods[0]]
    ]
    best = {c: round(max(metrics[m][c] for m in methods), 3) for c in cols}
    header = " & ".join(c.replace("precision", "P").replace("recall", "R").replace("mrr", "MRR") for c in cols)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", f"Method & {header} \\\\", r"\midrule"]
    for m in methods:
        cells = [(r"\textbf{%.3f}" if round(metrics[m][c], 3) == best[c] else "%.3f") % metrics[m][c] for c in cols]
        lines.append(f"{METHOD_LABELS.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = os.path.join(cfg.figures_dir, "results_table.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


def pick_examples(cfg, queries):
    """Queries the fine-tuned model ranks right at 1 while the pretrained one misses the top 10."""
    a = cfg.attention
    if a.query_ids:
        return [q for q in queries if q.id in set(a.query_ids)]
    ranks = _load(os.path.join(cfg.results_dir, "ranks.json")) or {}
    ft, pre = ranks.get(a.method, {}), ranks.get("dpr_pretrained", {})
    chosen = [q for q in queries if ft.get(q.id) == 1 and (pre.get(q.id) or 999) > 10]
    return (chosen or queries)[: a.n_examples]


def attention_figures(cfg):
    a = cfg.attention
    has_ft = os.path.isfile(os.path.join(a.checkpoint, "query_encoder.pt"))
    if not has_ft:
        print(f"no fine-tuned checkpoint at {a.checkpoint}: attention figures show the pretrained model only")
    device = resolve_device(cfg.device)
    corpus = Corpus(cfg.dataset.name, os.path.join(cfg.base_path, cfg.data_dir))
    queries = to_queries(make_splits(corpus, cfg.dataset.get("val_size"), cfg.seed)[a.split])
    examples = pick_examples(cfg, queries)
    doc_text = {d.GetId(): d.GetText() for d in corpus_documents(corpus)}

    models = {"pretrained": load_encoders(cfg, None, device)}
    if has_ft:
        models["fine-tuned"] = load_encoders(cfg, a.checkpoint, device)
    layer_types = list(models["pretrained"][0].model.config.layer_types)
    names = layer_labels(len(layer_types), layer_types)

    for q in examples:
        doc = doc_text[q.relevant_document_ids[0]]
        maps = {m: enc[0].attention_maps(q.getQuery(), "query") for m, enc in models.items()}
        doc_maps = {m: enc[1].attention_maps(doc, "doc") for m, enc in models.items()}
        tokens = maps["pretrained"][0]
        keep = [i for i, t in enumerate(tokens) if t not in SPECIAL_TOKENS]
        labels = [clean_tokens(tokens)[i] for i in keep]

        # 1. head-averaged query self-attention in selected layers, one row per model
        fig, axes = plt.subplots(
            len(models),
            len(a.layers),
            figsize=(2.6 * len(a.layers), 2.8 * len(models)),
            squeeze=False,
            constrained_layout=True,
        )
        for r, (m, (_, att)) in enumerate(maps.items()):
            for c, layer in enumerate(a.layers):
                attn = att[layer].mean(0)[keep][:, keep]
                ax = axes[r, c]
                ax.imshow(attn, cmap="viridis", vmin=0, vmax=max(torch.quantile(attn.flatten(), 0.99).item(), 1e-6))
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
                ax.set_yticks(range(len(labels)), labels if c == 0 else [], fontsize=6)
                ax.grid(False)
                ax.set_title(f"{m}: {names[layer]}", fontsize=8)
        fig.suptitle(f"Query self-attention, head average, special tokens removed\n{q.getQuery()}", fontsize=9)
        _save(fig, os.path.join(cfg.figures_dir, f"attention_{q.id}.pdf"))

        # 2. per-head attention entropy (query), and the change after fine-tuning
        ents = {m: head_entropy(att) for m, (_, att) in maps.items()}
        panels = list(ents.items())
        if has_ft:
            panels.append(("fine-tuned - pretrained", ents["fine-tuned"] - ents["pretrained"]))
        fig, axes = plt.subplots(
            1, len(panels), figsize=(3.3 * len(panels), 4.2), squeeze=False, constrained_layout=True
        )
        vmax = max(e.max().item() for e in ents.values())
        for ax, (title, e) in zip(axes[0], panels):
            if title.startswith("fine-tuned -"):
                lim = max(e.abs().max().item(), 1e-6)
                im = ax.imshow(e, cmap="coolwarm", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            else:
                im = ax.imshow(e, cmap="magma", vmin=0, vmax=vmax, aspect="auto")
            ax.set_yticks(range(len(names)), names if ax is axes[0, 0] else [], fontsize=6)
            ax.set_xlabel("head")
            ax.grid(False)
            ax.set_title(title, fontsize=8)
            fig.colorbar(im, ax=ax, label="entropy (nats)" if ax is axes[0, 0] else None)
        fig.suptitle("Attention entropy per head (query)", fontsize=9)
        _save(fig, os.path.join(cfg.figures_dir, f"entropy_{q.id}.pdf"))

        # 3. attention-rollout token importance for the query and its relevant passage
        fig, axes = plt.subplots(
            len(models), 2, figsize=(12, 2.8 * len(models)), squeeze=False, gridspec_kw={"width_ratios": [1, 2.5]}
        )
        for r, m in enumerate(models):
            for c, (toks, att) in enumerate([maps[m], doc_maps[m]]):
                plot_token_importance(
                    toks,
                    token_importance(att, toks),
                    ax=axes[r, c],
                    top_k=a.top_k_tokens,
                    title=f"{m}: {'query' if c == 0 else 'relevant passage (top tokens)'}",
                )
        fig.tight_layout()
        _save(fig, os.path.join(cfg.figures_dir, f"importance_{q.id}.pdf"))


def run(cfg):
    os.makedirs(cfg.figures_dir, exist_ok=True)
    training_curves(cfg)
    results_figures(cfg)
    attention_figures(cfg)


@hydra.main(config_path="../../configs", config_name="visualize", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
