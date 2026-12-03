"""Adapted from https://github.com/ElodinLaarz/attention-is-all-you-need/blob/main/backend/app.py"""

import matplotlib.pyplot as plt
import torch
from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query


SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[MASK]"}


def clean_tokens(tokens: list[str]) -> list[str]:
    """ModernBERT's BPE marks a leading space with 'Ġ' and a newline with 'Ċ'; makes labels readable."""
    return [t.replace("Ġ", "").replace("Ċ", "\\n") or "␣" for t in tokens]


def drop_special_tokens(maps: torch.Tensor, tokens: list[str]):
    """
    Remove [CLS]/[SEP] rows and columns from maps [..., L, L].
    Remaining rows do not sum to 1 thus.
    """
    keep = torch.tensor([i for i, t in enumerate(tokens) if t not in SPECIAL_TOKENS])
    return maps.index_select(-2, keep).index_select(-1, keep), [tokens[i] for i in keep.tolist()]


def layer_labels(n_layers: int, layer_types: list[str] | None = None) -> list[str]:
    """'layer 3 (global)' / 'layer 4 (local)', from encoder.model.config.layer_types."""
    if layer_types is None:
        return [f"layer {i}" for i in range(n_layers)]
    return [f"layer {i} ({'global' if t == 'full_attention' else 'local'})" for i, t in enumerate(layer_types)]


def plot_attention_heatmap(
    attn: torch.Tensor, tokens: list[str], ax=None, title: str = "", vmax_quantile: float = 0.99, max_labels: int = 60
):
    """
    One attention map [L, L]. Row i = attending token (query), column j = attended token (key).
    The colour scale is clipped so color scheme is well-balanced.
    """
    attn = attn.float().cpu()
    if ax is None:
        size = min(12, 2 + 0.25 * len(tokens))
        _, ax = plt.subplots(figsize=(size, size))
    vmax = max(torch.quantile(attn.flatten(), vmax_quantile).item(), 1e-6)
    im = ax.imshow(attn, cmap="viridis", vmin=0, vmax=vmax)
    if len(tokens) <= max_labels:
        labels = clean_tokens(tokens)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    else:
        ax.set_xlabel("attended position (key)")
        ax.set_ylabel("attending position (query)")
    ax.set_title(title, fontsize=9)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_attention_grid(
    maps: torch.Tensor,
    tokens: list[str],
    layers=None,
    heads=None,
    layer_types: list[str] | None = None,
    cell_size: float = 3.5,
    max_labels: int = 30,
):
    """
    Grid of heatmaps from maps [n_layers, n_heads, L, L]: one row per layer, one column per head.
    layers: layer indices (default all). heads: head indices or "mean" (default ["mean"], the head average).
    """
    layers = list(range(maps.shape[0])) if layers is None else list(layers)
    heads = ["mean"] if heads is None else list(heads)
    names = layer_labels(maps.shape[0], layer_types)
    fig, axes = plt.subplots(
        len(layers), len(heads), figsize=(cell_size * len(heads), cell_size * len(layers)), squeeze=False
    )
    for r, layer in enumerate(layers):
        for c, head in enumerate(heads):
            attn = maps[layer].mean(0) if head == "mean" else maps[layer, head]
            plot_attention_heatmap(
                attn, tokens, ax=axes[r, c], title=f"{names[layer]}, head {head}", max_labels=max_labels
            )
    fig.tight_layout()
    return fig


def plot_layer_overview(
    maps: torch.Tensor, layer_types: list[str] | None = None, cols: int = 6, cell_size: float = 2.5
):
    """Head-averaged map of every layer in one figure."""
    n_layers = maps.shape[0]
    rows = -(-n_layers // cols)
    names = layer_labels(n_layers, layer_types)
    fig, axes = plt.subplots(rows, cols, figsize=(cell_size * cols, cell_size * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= n_layers:
            ax.axis("off")
            continue
        attn = maps[i].mean(0)
        ax.imshow(attn, cmap="viridis", vmin=0, vmax=max(torch.quantile(attn.flatten(), 0.99).item(), 1e-6))
        ax.set_title(names[i], fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def head_entropy(maps: torch.Tensor) -> torch.Tensor:
    """
    Mean attention entropy per head, [n_layers, n_heads] in nats.
    Low = the head focuses on a few tokens; high = it spreads attention broadly.
    """
    p = maps.float().clamp_min(1e-12)
    return -(p * p.log()).sum(-1).mean(-1)


def plot_head_entropy(maps: torch.Tensor, layer_types: list[str] | None = None, ax=None):
    """n_layers x n_heads heads in one heatmap, coloured by attention entropy."""
    ent = head_entropy(maps)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.5 * ent.shape[1] + 3, 0.3 * ent.shape[0] + 1.5))
    im = ax.imshow(ent, cmap="magma", aspect="auto")
    ax.set_xticks(range(ent.shape[1]))
    ax.set_yticks(range(ent.shape[0]), layer_labels(ent.shape[0], layer_types), fontsize=7)
    ax.set_xlabel("head")
    ax.set_title("Attention entropy per head (nats)", fontsize=9)
    ax.figure.colorbar(im, ax=ax)
    return ax


def attention_rollout(maps: torch.Tensor, residual_weight: float = 0.5) -> torch.Tensor:
    """
    How much each output position draws on each input token
    across all layers. maps [n_layers, n_heads, L, L] -> [L, L]. Heads are averaged and the residual
    connection is modelled as identity with weight residual_weight.
    """
    eye = torch.eye(maps.shape[-1])
    rollout = eye
    for layer in maps.float():
        a = residual_weight * eye + (1 - residual_weight) * layer.mean(0)
        rollout = (a / a.sum(-1, keepdim=True)) @ rollout
    return rollout


def token_importance(maps: torch.Tensor, tokens=None, pooling: str = "mean", exclude_special: bool = True):
    """
    Share of the pooled embedding attributed to each input token, [L] summing to 1. pooling: 'mean' averages
    the rollout rows of all positions (mean pooling), 'cls' takes row 0. exclude_special drops [CLS]/[SEP],
    which otherwise absorb most of the mass as attention sinks.
    """
    rollout = attention_rollout(maps)
    scores = rollout[0] if pooling == "cls" else rollout.mean(0)
    if exclude_special and tokens is not None:
        scores = scores * torch.tensor([t not in SPECIAL_TOKENS for t in tokens], dtype=scores.dtype)
    return scores / scores.sum()


def plot_token_importance(tokens, scores, ax=None, title: str = "", top_k: int = 30, color: str = "#257de0"):
    """Bar per token. Long texts: the top_k tokens, kept in text order and labelled with their position."""
    scores = scores.float().cpu()
    labels = clean_tokens(tokens)
    idx = list(range(len(tokens)))
    if len(tokens) > top_k:
        idx = sorted(scores.topk(top_k).indices.tolist())
        labels = [f"{labels[i]} @{i}" for i in idx]
    else:
        labels = [labels[i] for i in idx]
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, 0.3 * len(idx)), 3))
    ax.bar(range(len(idx)), scores[idx], color=color, width=0.8)
    ax.set_xticks(range(len(idx)), labels, rotation=90, fontsize=7)
    ax.set_ylabel("share of embedding")
    ax.set_title(title, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def retrieveQueryAndGetRelevancies(model: Retriever, queries: list[Query], k: int):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.

    Returns a list of lists of booleans that are True when the retrieved document matches the ground truth of that query.
    """
    N = len(queries)
    retrieved_documents = model.Lookup(queries=[query.getQuery() for query in queries], k=k)
    relevancies = []
    for i in range(N):
        query_relevancies = []
        for document in retrieved_documents[i]:
            if queries[i].isDocumentRelevant(document):
                query_relevancies.append(True)
            else:
                query_relevancies.append(False)
        relevancies.append(query_relevancies)
    return relevancies
