import os
import shutil
import tempfile
from datasets import Dataset, DatasetDict, load_from_disk
from src.data_utils.download_retrieval_datasets import get_fiqa_dataset, get_squad_dataset


class Corpus:
    def __init__(self, dataset_name: str, base_dir: str):
        self.dataset_name = dataset_name
        save_dir = f"{base_dir}/{self.dataset_name}"
        if not os.path.exists(save_dir):
            with tempfile.TemporaryDirectory(prefix=f"{dataset_name}_raw_", ignore_cleanup_errors=True) as raw_data_dir:
                self.ds = self.__load_data(base_dir=raw_data_dir)
                self.__rename_columns()
                self.__assign_ids()
                DatasetDict(self.ds).save_to_disk(save_dir)
                self.ds = load_from_disk(save_dir)
            print(f"Saved {self.dataset_name} dataset to path {save_dir}.")
        else:
            self.ds = load_from_disk(save_dir)
        self.relevant_ids = {
            q: d for split in self.ds.values() for q, d in zip(split["query_id"], split["document_id"])
        }

    @property
    def train(self):
        return self.ds.get("train", None)

    @property
    def val(self):
        return self.ds.get("validation", None)

    @property
    def test(self):
        return self.ds.get("test", None)

    @property
    def all_documents(self):
        """One row per unique document, in the format DocumentDataset expects."""
        unique = {}
        for split in self.ds.values():
            for texts, ids in zip(split["text"], split["document_id"]):
                for text, _id in zip(texts, ids):
                    unique.setdefault(_id, text)
        return Dataset.from_dict({"text": [[t] for t in unique.values()], "document_id": [[i] for i in unique]})

    def __load_data(self, base_dir) -> dict[Dataset]:
        assert self.dataset_name in ["squad", "fiqa"], (
            f'Dataset {self.dataset_name} not supported. Options are ["squad", "fiqa"]'
        )

        if self.dataset_name == "fiqa":
            ds = get_fiqa_dataset(base_dir)

        elif self.dataset_name == "squad":
            ds = get_squad_dataset(base_dir)

        return {key: ds[key] for key in ds.keys()}

    def __rename_columns(self):
        column_mapping = {"fiqa": "ground_truths", "squad": "context"}
        for key in self.ds:
            self.ds[key] = self.ds[key].rename_column(column_mapping[self.dataset_name], "text")
            if self.dataset_name == "squad":
                self.ds[key] = self.ds[key].map(lambda b: {"text": [[c] for c in b["text"]]}, batched=True)
            # Drop empty answers and queries without an answer
            self.ds[key] = self.ds[key].map(
                lambda b: {"text": [[t for t in texts if t.strip()] for texts in b["text"]]}, batched=True
            )
            n_before = self.ds[key].num_rows
            self.ds[key] = self.ds[key].filter(lambda x: len(x["text"]) > 0)
            if self.ds[key].num_rows < n_before:
                print(
                    f"[{self.dataset_name}/{key}] dropped {n_before - self.ds[key].num_rows} queries with no non-empty documents"
                )

    def __assign_ids(self):
        q_id_counter = 0
        text_to_doc_id = {}
        for key in self.ds:
            query_ids, document_ids = [], []
            for documents in self.ds[key]["text"]:
                query_ids.append(f"q{q_id_counter}")
                q_id_counter += 1
                ids = []
                for doc in documents:
                    if doc not in text_to_doc_id:
                        text_to_doc_id[doc] = f"doc{len(text_to_doc_id)}"
                    ids.append(text_to_doc_id[doc])
                document_ids.append(ids)
            self.ds[key] = self.ds[key].add_column("query_id", query_ids)
            self.ds[key] = self.ds[key].add_column("document_id", document_ids)
