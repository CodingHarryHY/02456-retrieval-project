"""Device selection and loading/saving of (query, doc) TransformerEncoder pairs."""

import os

import torch

from src.retrievers.models.encoder import TransformerEncoder


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_encoders(cfg, ckpt_dir: str | None = None, device: str = "cpu", shared: bool = True):
    """
    (query_encoder, doc_encoder). ckpt_dir=None: the pretrained backbone from config/model/encoder.yaml.
    A checkpoint without doc_encoder.pt was trained with a shared encoder, so both are the same module.
    """
    query_encoder = TransformerEncoder(cfg)
    if ckpt_dir is not None:
        query_encoder.model.load_state_dict(_load(os.path.join(ckpt_dir, "query_encoder.pt")))
        doc_path = os.path.join(ckpt_dir, "doc_encoder.pt")
        shared = not os.path.exists(doc_path)
    doc_encoder = query_encoder
    if not shared:
        doc_encoder = TransformerEncoder(cfg)
        if ckpt_dir is not None:
            doc_encoder.model.load_state_dict(_load(doc_path))
    return query_encoder.to(device), doc_encoder.to(device)


def save_encoders(out_dir: str, query_encoder: TransformerEncoder, doc_encoder: TransformerEncoder):
    """ModernBertModel state dicts, the same format as HF AutoModel, so HFEncoderAdapter(checkpoint_path=...) loads them too."""
    os.makedirs(out_dir, exist_ok=True)
    torch.save(query_encoder.model.state_dict(), os.path.join(out_dir, "query_encoder.pt"))
    if doc_encoder is not query_encoder:
        torch.save(doc_encoder.model.state_dict(), os.path.join(out_dir, "doc_encoder.pt"))


def _load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)