import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(queries, documents.T)
        batch_size = queries.size(0)
        targets = torch.arange(batch_size, device=queries.device)
        loss = F.cross_entropy(scores, targets)
        return loss