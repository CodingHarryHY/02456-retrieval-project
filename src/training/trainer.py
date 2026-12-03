import json
import os
import time
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.data_utils.document import Document
from src.data_utils.query import Query
from src.evaluation.retrieval import dense_retriever, evaluate_retrieved, retrieve
from src.retrievers.models.encoder import TransformerEncoder
from src.training.data import Pair, false_negative_mask
from src.training.encoders import save_encoders
from src.training.loss import DPRLoss


class DPRTrainer:
    """
    Fine-tunes a query/passage bi-encoder (shared or separate TransformerEncoders) with in-batch negatives:
    every other passage in the batch is a negative for a query, except passages also relevant to it.
    Validates retrieval on the full corpus after every epoch (epoch 0 = the pretrained model) and keeps the best.
    """

    def __init__(self, query_encoder: TransformerEncoder, doc_encoder: TransformerEncoder, cfg, device: str):
        self.query_encoder = query_encoder
        self.doc_encoder = doc_encoder
        self.cfg = cfg  # the `train` config group
        self.device = device
        self.encoders = [query_encoder] if query_encoder is doc_encoder else [query_encoder, doc_encoder]
        self.params = [p for enc in self.encoders for p in enc.parameters()]
        self.criterion = DPRLoss(temperature=cfg.temperature)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.use_bf16 = cfg.precision == "bf16" and device.startswith("cuda")
        if cfg.gradient_checkpointing:
            for enc in self.encoders:
                enc.model.gradient_checkpointing_enable()

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.use_bf16 else nullcontext()

    def train_step(self, batch: list[Pair]) -> float:
        q = self.query_encoder.tokenize([p.query for p in batch], "query").to(self.device)
        d = self.doc_encoder.tokenize([p.doc for p in batch], "doc").to(self.device)
        with self.autocast():
            q_emb = self.query_encoder(q["input_ids"], q["attention_mask"])
            d_emb = self.doc_encoder(d["input_ids"], d["attention_mask"])
        loss = self.criterion(q_emb, d_emb, false_negative_mask(batch).to(self.device))

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()

    def validate(self, documents: list[Document], queries: list[Query]) -> dict:
        with self.autocast():
            retriever = dense_retriever(self.query_encoder, self.doc_encoder, documents, self.cfg.eval_batch_size)
            retrieved = retrieve(retriever, queries, k=self.cfg.val_k)
        return evaluate_retrieved(retrieved, queries, [self.cfg.val_k])[0]

    def fit(self, pairs: list[Pair], documents: list[Document], val_queries: list[Query], out_dir: str) -> dict:
        cfg = self.cfg
        loader = DataLoader(pairs, batch_size=cfg.batch_size, shuffle=True, drop_last=True, collate_fn=list)
        if len(loader) == 0:
            raise ValueError(f"{len(pairs)} training pairs is less than one batch of {cfg.batch_size}")
        total_steps = cfg.epochs * len(loader)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, int(cfg.warmup_ratio * total_steps), total_steps
        )

        history = {"steps": [], "epochs": []}
        history_path = os.path.join(out_dir, "history.json")

        def log_epoch(epoch: int, train_loss: float | None, seconds: float):
            t0 = time.perf_counter()
            metrics = self.validate(documents, val_queries)
            history["epochs"].append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_seconds": seconds,
                    "val_seconds": time.perf_counter() - t0,
                    **metrics,
                }
            )
            print(f"[epoch {epoch}] train_loss={train_loss} val={metrics}", flush=True)
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
            return metrics[cfg.select_metric]

        log_epoch(0, None, 0.0)  # pretrained model
        best = float("-inf")
        step = 0
        for epoch in range(1, cfg.epochs + 1):
            for enc in self.encoders:
                enc.train()
            t0, epoch_loss, window = time.perf_counter(), 0.0, []
            for batch in loader:
                loss = self.train_step(batch)
                step += 1
                epoch_loss += loss
                window.append(loss)
                if step % cfg.log_every == 0:
                    lr = self.scheduler.get_last_lr()[0]
                    history["steps"].append({"step": step, "epoch": epoch, "loss": sum(window) / len(window), "lr": lr})
                    print(
                        f"[epoch {epoch} step {step}/{total_steps}] loss={history['steps'][-1]['loss']:.4f} lr={lr:.2e}",
                        flush=True,
                    )
                    window = []

            score = log_epoch(epoch, epoch_loss / len(loader), time.perf_counter() - t0)
            if score > best:
                best = score
                save_encoders(os.path.join(out_dir, "best"), self.query_encoder, self.doc_encoder)
                print(f"  new best {cfg.select_metric}={score:.4f}, saved to {out_dir}/best", flush=True)

        if cfg.save_last:
            save_encoders(os.path.join(out_dir, "last"), self.query_encoder, self.doc_encoder)
        return history
