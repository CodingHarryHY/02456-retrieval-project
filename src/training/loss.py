import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(
        self, queries: torch.Tensor, documents: torch.Tensor, false_negatives: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        queries, documents: [B, D]. documents[i] is the positive of queries[i], all other rows are in-batch negatives.
        false_negatives: optional bool [B, B], True where documents[j] (j != i) is also relevant to queries[i];
        those logits are dropped so the model is not pushed away from a correct passage.
        """
        q_norm = F.normalize(queries.float(), p=2, dim=-1)
        d_norm = F.normalize(documents.float(), p=2, dim=-1)

        logits = torch.matmul(q_norm, d_norm.T) / self.temperature
        if false_negatives is not None:
            logits = logits.masked_fill(false_negatives, float("-inf"))
        targets = torch.arange(queries.size(0), device=queries.device)
        return F.cross_entropy(logits, targets)
