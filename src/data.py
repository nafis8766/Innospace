"""Dataset loading, auditing, normalization, and cleaning for SentNoB."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from normalizer import normalize

DATASET_REPO = "khondoker/SentNoB"
LABEL_NAMES = {0: "Neutral", 1: "Positive", 2: "Negative"}


def canonical_key(norm_text: str) -> str:
    """Strip punctuation and spacing for duplicate and leakage detection."""
    return re.sub(r"[^\w\u0980-\u09FF]+", "", norm_text)


def normalize_text(text: object) -> str:
    """Apply csebuetnlp/normalizer and strip leading/trailing whitespace."""
    return normalize(str(text)).strip()


def load_raw_splits(repo_id: str = DATASET_REPO) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download official Train.csv, Val.csv, and Test.csv separately."""
    train = pd.read_csv(hf_hub_download(repo_id, "Train.csv", repo_type="dataset"))
    val = pd.read_csv(hf_hub_download(repo_id, "Val.csv", repo_type="dataset"))
    test = pd.read_csv(hf_hub_download(repo_id, "Test.csv", repo_type="dataset"))
    for df in (train, val, test):
        df["row_id"] = df.index.astype(int)
        df["text"] = df["Data"].map(normalize_text)
        df["label"] = df["Label"].astype(int)
        df["canon"] = df["text"].map(canonical_key)
    return train, val, test


def inspect_obvious_load(repo_id: str = DATASET_REPO) -> Dict[str, object]:
    """Verify what datasets.load_dataset(repo_id) returns without explicit files."""
    ds = load_dataset(repo_id)
    return {
        "splits": list(ds.keys()),
        "row_counts": {k: len(ds[k]) for k in ds},
    }


def _drop_conflicts_and_dedup(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Remove groups with conflicting labels, then deduplicate on canonical key."""
    label_nunique = df.groupby("canon")["label"].nunique()
    conflict_keys = set(label_nunique[label_nunique > 1].index)
    conflict_mask = df["canon"].isin(conflict_keys)
    n_conflict_rows = int(conflict_mask.sum())
    df_no_conf = df[~conflict_mask]
    n_before_dedup = len(df_no_conf)
    df_clean = df_no_conf.drop_duplicates(subset=["canon"], keep="first").reset_index(drop=True)
    n_dedup_rows = int(n_before_dedup - len(df_clean))
    return df_clean, n_conflict_rows, n_dedup_rows


@dataclass
class CleanDatasetResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    audit: Dict[str, object]


def load_and_clean_sentnob(repo_id: str = DATASET_REPO) -> CleanDatasetResult:
    """Load SentNoB splits, clean Train and Val, and keep Test completely unchanged."""
    train_raw, val_raw, test_raw = load_raw_splits(repo_id)

    test_canons = set(test_raw["canon"])
    val_raw_canons = set(val_raw["canon"])
    test_norm = set(test_raw["text"])
    val_norm = set(val_raw["text"])

    # Clean Val: remove Test overlaps, conflicting labels, and canonical duplicates.
    val_no_test = val_raw[~val_raw["canon"].isin(test_canons)]
    n_val_test_overlap = int(len(val_raw) - len(val_no_test))
    val_clean, n_val_conf_rows, n_val_dedup_rows = _drop_conflicts_and_dedup(val_no_test)

    # Clean Train: remove Test & Val overlaps, conflicting labels, and canonical duplicates.
    train_no_test = train_raw[~train_raw["canon"].isin(test_canons)]
    n_train_test_overlap = int(len(train_raw) - len(train_no_test))
    train_no_val = train_no_test[~train_no_test["canon"].isin(val_raw_canons)]
    n_train_val_overlap = int(len(train_no_test) - len(train_no_val))
    train_clean, n_train_conf_rows, n_train_dedup_rows = _drop_conflicts_and_dedup(train_no_val)

    # Keep official Test unchanged (all 1,586 rows, original row_id and labels).
    test_clean = test_raw.copy().reset_index(drop=True)

    # Sanity assertions: zero leakage into Val or Test.
    assert set(train_clean["canon"]).isdisjoint(test_canons)
    assert set(train_clean["canon"]).isdisjoint(set(val_clean["canon"]))
    assert set(val_clean["canon"]).isdisjoint(test_canons)
    assert len(test_clean) == len(test_raw)

    audit = {
        "raw_counts": {
            "train": int(len(train_raw)),
            "val": int(len(val_raw)),
            "test": int(len(test_raw)),
            "total": int(len(train_raw) + len(val_raw) + len(test_raw)),
        },
        "raw_label_counts": {
            "train": {int(k): int(v) for k, v in train_raw["label"].value_counts().sort_index().items()},
            "val": {int(k): int(v) for k, v in val_raw["label"].value_counts().sort_index().items()},
            "test": {int(k): int(v) for k, v in test_raw["label"].value_counts().sort_index().items()},
        },
        "exact_normalized_overlaps": {
            "train_vs_test_rows": int(train_raw["text"].isin(test_norm).sum()),
            "train_vs_val_rows": int(train_raw["text"].isin(val_norm).sum()),
            "val_vs_test_rows": int(val_raw["text"].isin(test_norm).sum()),
        },
        "canonical_removed": {
            "val_test_overlap_rows": n_val_test_overlap,
            "val_conflict_rows": n_val_conf_rows,
            "val_duplicate_rows": n_val_dedup_rows,
            "train_test_overlap_rows": n_train_test_overlap,
            "train_val_overlap_rows": n_train_val_overlap,
            "train_conflict_rows": n_train_conf_rows,
            "train_duplicate_rows": n_train_dedup_rows,
        },
        "clean_counts": {
            "train": int(len(train_clean)),
            "val": int(len(val_clean)),
            "test": int(len(test_clean)),
        },
        "clean_label_counts": {
            "train": {int(k): int(v) for k, v in train_clean["label"].value_counts().sort_index().items()},
            "val": {int(k): int(v) for k, v in val_clean["label"].value_counts().sort_index().items()},
            "test": {int(k): int(v) for k, v in test_clean["label"].value_counts().sort_index().items()},
        },
    }

    keep_cols = ["row_id", "Data", "text", "label"]
    return CleanDatasetResult(
        train=train_clean[keep_cols],
        val=val_clean[keep_cols],
        test=test_clean[keep_cols],
        audit=audit,
    )


if __name__ == "__main__":
    import json

    obvious = inspect_obvious_load()
    print("Obvious load_dataset() result:", json.dumps(obvious, indent=2))
    res = load_and_clean_sentnob()
    print("Audit summary:", json.dumps(res.audit, indent=2))
