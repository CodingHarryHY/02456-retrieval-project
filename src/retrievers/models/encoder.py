import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from transformers import ModernBertConfig, ModernBertModel, AutoTokenizer


class TransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        m = self.cfg.model
        attn_impl = m.get("attn_implementation", "sdpa")
        if m.get("backbone", "scratch") == "pretrained":
            self.model = ModernBertModel.from_pretrained(m.pretrained_name, attn_implementation=attn_impl)
            self.tokenizer = AutoTokenizer.from_pretrained(m.pretrained_name)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
            config = ModernBertConfig(
                vocab_size=len(self.tokenizer),
                hidden_size=m.emb_dim,
                num_attention_heads=m.n_heads,
                num_hidden_layers=m.n_layers,
                intermediate_size=m.feed_forward_dim,
                max_position_embeddings=m.get("max_seq_len", 512),
                global_attn_every_n_layers=m.get("global_attn_every_n_layers", 3),
                local_attention=m.get("local_attention", 128),
                pad_token_id=self.tokenizer.pad_token_id,
                cls_token_id=self.tokenizer.cls_token_id,
                sep_token_id=self.tokenizer.sep_token_id,
            )
            self.model = ModernBertModel(config, attn_implementation=attn_impl)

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

    def forward(self, input_ids, attention_mask, output_attentions=False):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=output_attentions)
        emb = self.pool(out.last_hidden_state, attention_mask)
        return (emb, out.attentions) if output_attentions else emb
