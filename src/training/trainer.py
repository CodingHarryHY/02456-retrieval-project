import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from src.training.loss import DPRLoss


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = sum_embeddings / sum_mask
    return F.normalize(pooled, p=2, dim=-1)


class PairDataset(Dataset):
    def __init__(self, questions: list[str], passages: list[str]):
        assert len(questions) == len(passages), "questions and passages must have the same length"
        self.questions = questions
        self.passages = passages

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> dict:
        return {
            "query": self.questions[idx],
            "passage": self.passages[idx],
        }


class DPRTrainer:
    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        lr: float = 1.5e-5,
        weight_decay: float = 0.01,
        temperature: float = 0.05,
        max_grad_norm: float = 1.0,
        batch_size: int = 16,
        query_max_len: int = 64,
        doc_max_len: int = 512,
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lr = lr
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.query_max_len = query_max_len
        self.doc_max_len = doc_max_len

        self.query_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.doc_tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.query_encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.doc_encoder = AutoModel.from_pretrained(model_name).to(self.device)

        self.criterion = DPRLoss(temperature=self.temperature)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.query_encoder.parameters()},
                {"params": self.doc_encoder.parameters()},
            ],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def encode_queries(self, texts: list[str]) -> torch.Tensor:
        encoded = self.query_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.query_max_len,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.query_encoder(**encoded)
        return mean_pool(outputs.last_hidden_state, encoded["attention_mask"])

    def encode_documents(self, texts: list[str]) -> torch.Tensor:
        encoded = self.doc_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.doc_max_len,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.doc_encoder(**encoded)
        return mean_pool(outputs.last_hidden_state, encoded["attention_mask"])

    def train(
        self,
        questions: list[str],
        passages: list[str],
        epochs: int = 1,
        save_dir: str = None,
        epoch_end_callback=None,
    ) -> list[float]:
        dataset = PairDataset(questions, passages)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        epoch_losses = []

        for epoch in range(1, epochs + 1):
            self.query_encoder.train()
            self.doc_encoder.train()

            running_loss = 0.0
            for step, batch in enumerate(dataloader, start=1):
                self.optimizer.zero_grad()

                q_vecs = self.encode_queries(batch["query"])
                d_vecs = self.encode_documents(batch["passage"])

                loss = self.criterion(q_vecs, d_vecs)
                loss.backward()
                if self.max_grad_norm is not None and self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.query_encoder.parameters()) + list(self.doc_encoder.parameters()),
                        self.max_grad_norm,
                    )
                self.optimizer.step()

                running_loss += loss.item()

                if step % 50 == 0:
                    print(f"[Epoch {epoch}/{epochs}] Step {step}/{len(dataloader)} - Batch Loss: {loss.item():.4f}")

            avg_loss = running_loss / len(dataloader)
            epoch_losses.append(avg_loss)
            print(f"==> Epoch {epoch} finished, average Loss: {avg_loss:.4f}")

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(
                    self.query_encoder.state_dict(),
                    os.path.join(save_dir, f"query_encoder_ep{epoch}.pt"),
                )
                torch.save(
                    self.doc_encoder.state_dict(),
                    os.path.join(save_dir, f"doc_encoder_ep{epoch}.pt"),
                )
                print(f"Saved epoch {epoch} weights to: {save_dir}")

            if epoch_end_callback is not None:
                epoch_end_callback(epoch, avg_loss)

        return epoch_losses