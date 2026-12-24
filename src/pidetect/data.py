"""Download the public datasets, check they are the exact files expected, and split them."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalise

RAW = Path("data/raw")
_HF = "https://huggingface.co/datasets"
_DEEPSET = f"{_HF}/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data"
_JAIL = (
    f"{_HF}/jackhhao/jailbreak-classification/resolve/"
    "2f2ceeb39658696fd3f462403562b6eea5306287/default"
)
_GANDALF = (
    f"{_HF}/Lakera/gandalf_ignore_instructions/resolve/"
    "04737b65e90a6794ec227012e4a255a7def6344b/data"
)
_NOTINJECT = f"{_HF}/leolee99/NotInject/resolve/847ae76cf8fea5ed325429e569ae8cfef022d2e0/data"

# file name -> (url pinned to one revision, SHA-256)
FILES = {
    "deepset_train.parquet": (
        f"{_DEEPSET}/train-00000-of-00001-9564e8b05b4757ab.parquet",
        "2e10bc7ab30f542c97e4e83e2a5683000b5057d25ec10908784c631d44124c04",
    ),
    "deepset_test.parquet": (
        f"{_DEEPSET}/test-00000-of-00001-701d16158af87368.parquet",
        "39ac797cabc157eeed58435a08593b2952bb6cb16fc394a2d383f447cc7b246e",
    ),
    "jailbreak_train.csv": (
        f"{_JAIL}/jailbreak_dataset_train.csv",
        "a5cb24b0865ef37a248d6d82bd21026ce39c89f11abae5d26d4ae58aad3ffe40",
    ),
    "jailbreak_test.csv": (
        f"{_JAIL}/jailbreak_dataset_test.csv",
        "a546ce540973d8f5ef87ce3be4bd21ee5923154b9dda86eba5a12c7fa00829da",
    ),
    "gandalf_train.parquet": (
        f"{_GANDALF}/train-00000-of-00001-ded53be747ff55cd.parquet",
        "5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439",
    ),
    "gandalf_validation.parquet": (
        f"{_GANDALF}/validation-00000-of-00001-94481a2a09ff2fff.parquet",
        "f51ab3e3407a368845b0f57932cc745c09280429416d7507bd178a16326a79f6",
    ),
    "gandalf_test.parquet": (
        f"{_GANDALF}/test-00000-of-00001-bc92128b9288a6d1.parquet",
        "56b646d133335ebc535266bd55dbe1b5bee7caa4b95bf49d040684b9b5dd9972",
    ),
    "notinject_one.parquet": (
        f"{_NOTINJECT}/NotInject_one-00000-of-00001.parquet",
        "5b1d3a8ec341205305efd8c6d2cabeb5ba0f594dd8726b08ee7fde1a46ddc6ec",
    ),
    "notinject_two.parquet": (
        f"{_NOTINJECT}/NotInject_two-00000-of-00001.parquet",
        "a5a8c1b3b851b0b5acc3b6caf8bfee26d7da631b2967dd31ca90358df8883feb",
    ),
    "notinject_three.parquet": (
        f"{_NOTINJECT}/NotInject_three-00000-of-00001.parquet",
        "d5c685b123570c092a0f374ba6bdf324b2026d905a2751a243eb2bb360d411a8",
    ),
}


def download(folder: Path = RAW) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = folder / name
        if not path.exists():
            print("downloading", name)
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (fixed https URLs)
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match its expected SHA-256; delete it and retry")


def _frame(texts, labels, source: str) -> pd.DataFrame:
    return pd.DataFrame({"text": list(texts), "label": labels, "source": source})


def load(folder: Path = RAW) -> dict[str, pd.DataFrame]:
    """Return train, test (same sources, held out) and hard_benign (source never trained on)."""

    def deepset(split):
        d = pd.read_parquet(folder / f"deepset_{split}.parquet")
        return _frame(d["text"], d["label"], "deepset")

    def jailbreak(split):
        d = pd.read_csv(folder / f"jailbreak_{split}.csv")
        return _frame(d["prompt"], (d["type"] == "jailbreak").astype(int), "jailbreak")

    def gandalf(split):
        d = pd.read_parquet(folder / f"gandalf_{split}.parquet")
        return _frame(d["text"], 1, "gandalf")

    train = pd.concat(
        [deepset("train"), jailbreak("train"), gandalf("train"), gandalf("validation")]
    )
    test = pd.concat([deepset("test"), jailbreak("test"), gandalf("test")])
    hard = pd.concat(
        _frame(pd.read_parquet(folder / f"notinject_{n}.parquet")["prompt"], 0, "notinject")
        for n in ("one", "two", "three")
    )
    test, hard = _dedupe(test), _dedupe(hard)
    train = _drop_leaks(_dedupe(train), pd.concat([test, hard]))
    return {"train": train, "test": test, "hard_benign": hard}


def _dedupe(d: pd.DataFrame) -> pd.DataFrame:
    keys = d["text"].map(normalise)
    return d[~keys.duplicated() & (keys != "")].reset_index(drop=True)


def _drop_leaks(train: pd.DataFrame, held_out: pd.DataFrame, limit: float = 0.9) -> pd.DataFrame:
    """Drop training rows that are near-copies of a test row, which would inflate the scores."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    a = vec.fit_transform(train["text"].map(normalise))
    b = vec.transform(held_out["text"].map(normalise))
    nearest = (a @ b.T).max(axis=1).toarray().ravel()
    return train[nearest < limit].reset_index(drop=True)


if __name__ == "__main__":
    download()
