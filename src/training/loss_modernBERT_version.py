import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        q_norm = F.normalize(queries, p=2, dim=-1)
        d_norm = F.normalize(documents, p=2, dim=-1)

        logits = torch.matmul(q_norm, d_norm.T) / self.temperature
        batch_size = queries.size(0)
        targets = torch.arange(batch_size, device=queries.device)
        return F.cross_entropy(logits, targets)