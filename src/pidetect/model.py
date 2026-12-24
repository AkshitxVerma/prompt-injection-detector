"""The classifier: TF-IDF over words and characters, then logistic regression.

The model is saved as plain numbers and JSON. The usual choice, pickle, runs code
when a file is opened, which is a poor fit for a security tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .text import normalise

MODEL_DIR = Path(__file__).parent / "model"
MAX_CHARS = 20_000

VECTORIZERS = {
    "word": {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 20_000,
        "sublinear_tf": True,
        "token_pattern": r"(?u)\b\w+\b",
    },
    "char": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "min_df": 3,
        "max_features": 40_000,
        "sublinear_tf": True,
    },
}


@dataclass
class Signal:
    text: str
    weight: float


@dataclass
class Result:
    score: float
    flagged: bool
    threshold: float
    signals: list[Signal]


class Detector:
    def __init__(self, kinds: tuple[str, ...] = ("word", "char"), c: float = 10.0):
        self.kinds = kinds
        self.c = c
        self.threshold = 0.5
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.coef = np.zeros(0)
        self.intercept = 0.0

    def fit(self, texts: list[str], labels: list[int], weights=None) -> Detector:
        clean = [normalise(t) for t in texts]
        self.vectorizers = {k: TfidfVectorizer(**VECTORIZERS[k]) for k in self.kinds}
        x = hstack([v.fit_transform(clean) for v in self.vectorizers.values()], format="csr")
        clf = LogisticRegression(alpha=1 / self.c, class_weight="balanced", max_iter=2000)
        clf.fit(x, labels, sample_weight=weights)
        self.coef, self.intercept = clf.coef_[0], float(clf.intercept_[0])
        return self

    def _features(self, texts: list[str]) -> csr_matrix:
        clean = [normalise(t) for t in texts]
        return hstack([v.transform(clean) for v in self.vectorizers.values()], format="csr")

    def scores(self, texts: list[str]) -> np.ndarray:
        z = self._features(texts) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def scan(self, text: str, top: int = 5) -> Result:
        if len(text) > MAX_CHARS:
            raise ValueError(f"Text is longer than {MAX_CHARS} characters")
        score = float(self.scores([text])[0])
        return Result(score, score >= self.threshold, self.threshold, self._signals(text, top))

    def _signals(self, text: str, top: int) -> list[Signal]:
        """Words and phrases that pushed this text towards 'attack'."""
        if "word" not in self.vectorizers:
            return []
        vec = self.vectorizers["word"]
        row = vec.transform([normalise(text)])
        names = vec.get_feature_names_out()
        offset = 0
        for kind, v in self.vectorizers.items():
            if kind == "word":
                break
            offset += len(v.vocabulary_)
        pushes = [
            (names[i], float(v * self.coef[offset + i]))
            for i, v in zip(row.indices, row.data, strict=True)
        ]
        pushes = sorted((p for p in pushes if p[1] > 0), key=lambda p: -p[1])
        return [Signal(name, round(weight, 3)) for name, weight in pushes[:top]]

    def save(self, folder: Path = MODEL_DIR) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {"coef": self.coef.astype(np.float32)}
        meta = {"kinds": self.kinds, "c": self.c, "intercept": self.intercept,
                "threshold": self.threshold, "terms": {}}
        for kind, vec in self.vectorizers.items():
            meta["terms"][kind] = vec.get_feature_names_out().tolist()
            arrays[f"idf_{kind}"] = vec.idf_.astype(np.float32)
        np.savez_compressed(folder / "weights.npz", **arrays)
        (folder / "model.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path = MODEL_DIR) -> Detector:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        det = cls(tuple(meta["kinds"]), meta["c"])
        det.intercept, det.threshold = meta["intercept"], meta["threshold"]
        with np.load(folder / "weights.npz", allow_pickle=False) as arrays:
            det.coef = arrays["coef"].astype(np.float64)
            for kind in det.kinds:
                vec = TfidfVectorizer(**VECTORIZERS[kind], vocabulary=meta["terms"][kind])
                vec.idf_ = arrays[f"idf_{kind}"].astype(np.float64)
                det.vectorizers[kind] = vec
        return det
