import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from transformers import ModernBertConfig, ModernBertModel, AutoTokenizer


def layer_types(n_layers: int, global_query: int):
    """Layer i attends globally if i % global_query == 0 otherwise in a local sliding window of 128 tokens."""
    return ["full_attention" if i % global_query == 0 else "sliding_attention" for i in range(n_layers)]


class TransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setup_model()

    @property
    def weights_dir(self) -> str:
        return os.path.join(self.cfg.get("base_path", "."), self.cfg.model.weights_dir)

    def setup_model(self):
        """
        Instantiate the model.
        """
        m = self.cfg.model
        if not os.path.isdir(self.weights_dir):
            raise FileNotFoundError(f"{self.weights_dir} not found, run `./run.sh --steps 4` to download {m.hf_repo}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.weights_dir)

        if m.backbone == "pretrained":
            self.model, info = ModernBertModel.from_pretrained(
                self.weights_dir, attn_implementation=m.attn_implementation, output_loading_info=True
            )

            if info["missing_keys"]:
                raise RuntimeError(f"Checkpoint is missing encoder weights: {info['missing_keys'][:5]}")

            self._check_architecture()

        elif m.backbone == "scratch":
            config = ModernBertConfig.from_pretrained(
                self.weights_dir,
                hidden_size=m.emb_dim,
                num_attention_heads=m.n_heads,
                num_hidden_layers=m.n_layers,
                intermediate_size=m.feed_forward_dim,
                global_attn_every_n_layers=m.global_attn_every_n_layers,
                layer_types=layer_types(m.n_layers, m.global_attn_every_n_layers),
                local_attention=m.local_attention,
                max_position_embeddings=m.max_position_embeddings,
                attn_implementation=m.attn_implementation,
            )
            self.model = ModernBertModel(config)
        else:
            raise ValueError(f"Unknown backbone {m.backbone!r}, expected 'pretrained' or 'scratch'")

    def _check_architecture(self):
        """Fails if configs/model/encoder.yaml does not describe the checkpoint that was loaded."""
        m, hf = self.cfg.model, self.model.config
        expected = {
            "hidden_size": m.emb_dim,
            "num_attention_heads": m.n_heads,
            "num_hidden_layers": m.n_layers,
            "intermediate_size": m.feed_forward_dim,
            "local_attention": m.local_attention,
            "max_position_embeddings": m.max_position_embeddings,
            "layer_types": layer_types(m.n_layers, m.global_attn_every_n_layers),
        }
        actual = {k: getattr(hf, k, None) for k in expected}
        actual["layer_types"] = list(
            getattr(hf, "layer_types", None) or layer_types(hf.num_hidden_layers, hf.global_attn_every_n_layers)
        )
        diff = {k: {"yaml": expected[k], "checkpoint": actual[k]} for k in expected if expected[k] != actual[k]}
        if diff:
            raise ValueError(f"configs/model/encoder.yaml does not match {self.weights_dir}/config.json: {diff}")

    def pool(self, x, attention_mask):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        p_type = self.cfg.model.pooling_type
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        if p_type == "cls":
            return x[:, 0]
        if p_type == "mean":
            return (x * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        if p_type == "max":
            return x.masked_fill(mask == 0, torch.finfo(x.dtype).min).max(1).values
        raise ValueError(f"Unknown pooling_type {p_type!r}")

    def tokenize(self, texts: list[str], kind: str):
        """kind: 'query' or 'doc', selects query_max_len or doc_max_len."""
        max_len = self.cfg.model.query_max_len if kind == "query" else self.cfg.model.doc_max_len
        return self.tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    def forward(self, input_ids, attention_mask, output_attentions=False):
        """Returns pooled embeddings [B, emb_dim]
        [B, n_heads, L, L] if output_attentions=True
        """

        if not output_attentions:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return self.pool(out.last_hidden_state, attention_mask)

        # switch to eager mode
        impl = self.model.config._attn_implementation
        if impl != "eager":
            self.model.set_attn_implementation("eager")
        try:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
        finally:
            if impl != "eager":
                self.model.set_attn_implementation(impl)
        return self.pool(out.last_hidden_state, attention_mask), out.attentions

    @torch.no_grad()
    def encode(self, texts: list[str], kind: str, batch_size: int = 32) -> torch.Tensor:
        """Inference: embeddings [len(texts), emb_dim] on CPU. kind: 'query' or 'doc'."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # sort for less padding
        chunks = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenize([texts[i] for i in order[start : start + batch_size]], kind).to(device)
            chunks.append(self(batch["input_ids"], batch["attention_mask"]).float().cpu())
        self.train(was_training)
        emb = torch.empty(len(texts), self.model.config.hidden_size)
        emb[order] = torch.cat(chunks)
        return emb

    @torch.no_grad()
    def attention_maps(self, text: str, kind: str = "query"):
        """
        For heatmaps: returns (tokens, attentions) for a single text, with attentions being a CPU tensor
        [n_layers, n_heads, L, L]. Row i is how much token i attends to every other token.
        """
        had_training = self.training
        self.eval()
        device = next(self.parameters()).device
        batch = self.tokenize([text], kind).to(device)
        _, attentions = self(batch["input_ids"], batch["attention_mask"], output_attentions=True)
        self.train(had_training)
        tokens = self.tokenizer.convert_ids_to_tokens(batch["input_ids"][0])
        return tokens, torch.stack([a[0].float().cpu() for a in attentions])
