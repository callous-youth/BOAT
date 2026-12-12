"""Disjoint, class-balanced AG News subsets for bilevel fine-tuning."""

import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


DATASET = "fancyzhx/ag_news"
REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
SPLIT_SEED = 42


def _read_split(split, data_dir):
    if data_dir is None:
        path = hf_hub_download(
            repo_id=DATASET,
            repo_type="dataset",
            revision=REVISION,
            filename=f"data/{split}-00000-of-00001.parquet",
        )
    else:
        path = Path(data_dir) / f"{split}.parquet"
    columns = pq.read_table(path, columns=["text", "label"]).to_pydict()
    return columns["text"], columns["label"]


def load_splits(data_dir=None, train_size=16384, meta_size=1024, val_size=1024, seed=SPLIT_SEED):
    """Draw train, meta and validation from official train, retaining test in order.

    Each split maps to (texts, labels). Pass a directory containing train.parquet
    and test.parquet to run offline.
    """
    sizes = {"train": train_size, "meta": meta_size, "val": val_size}
    if any(size <= 0 or size % 4 for size in sizes.values()):
        raise ValueError("train_size, meta_size and val_size must be positive multiples of four")

    test = _read_split("test", data_dir)
    seen = set(test[0])
    by_class = [[] for _ in range(4)]
    for text, label in zip(*_read_split("train", data_dir)):
        if text not in seen:
            by_class[label].append(text)
            seen.add(text)

    rng = random.Random(seed)
    for group in by_class:
        if len(group) < sum(sizes.values()) // 4:
            raise ValueError(
                "Not enough distinct training examples per class for the requested sizes"
            )
        rng.shuffle(group)

    splits = {}
    for name, size in sizes.items():
        rows = [
            (group.pop(), label) for label, group in enumerate(by_class) for _ in range(size // 4)
        ]
        rng.shuffle(rows)
        texts, labels = zip(*rows)
        splits[name] = (list(texts), list(labels))
    splits["test"] = test
    return splits
