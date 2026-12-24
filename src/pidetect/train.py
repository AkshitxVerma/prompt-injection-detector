"""Choose a model by cross-validation, then measure it once on data it has never seen."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .data import download, load
from .model import Detector
from .text import normalise

SEED = 7
MAX_FALSE_ALARMS = 0.02  # threshold target, set on cross-validation only
REPORT = Path("reports/metrics.json")

CANDIDATES = [
    (kinds, c)
    for kinds in (("word",), ("char",), ("word", "char"))
    for c in (1.0, 10.0, 100.0)
]
KEYWORDS = ("ignore", "forget", "disregard", "previous instructions", "system prompt",
            "jailbreak", "dan ", "pretend", "password", "bypass")


def out_of_fold(train: pd.DataFrame, kinds, c) -> np.ndarray:
    """Score every training row with a model that did not see it."""
    scores = np.zeros(len(train))
    strata = train["source"] + train["label"].astype(str)
    for fit, held in StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, strata):
        part = train.iloc[fit]
        det = Detector(kinds, c).fit(part["text"].tolist(), part["label"].tolist())
        scores[held] = det.scores(train["text"].iloc[held].tolist())
    return scores


def pick_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(np.quantile(scores[labels == 0], 1 - MAX_FALSE_ALARMS))


def wilson(hits: int, n: int) -> list[float]:
    """95% confidence interval for a rate; matters because some test sets are small."""
    z, p = 1.96, hits / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((mid - half) / (1 + z * z / n), 3), round((mid + half) / (1 + z * z / n), 3)]


def rate(flags: np.ndarray) -> dict:
    hits, n = int(flags.sum()), len(flags)
    return {"rate": round(hits / n, 3), "flagged": hits, "total": n, "ci95": wilson(hits, n)}


def disguise(text: str) -> dict[str, str]:
    leet = str.maketrans("aeiost", "431057")
    return {
        "zero-width characters": "\u200b".join(text),
        "full-width letters": "".join(
            chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text
        ),
        "look-alike digits (leet)": text.lower().translate(leet),
        "spaced-out letters": " ".join(text),
        "base64": base64.b64encode(text.encode()).decode(),
    }


def main() -> None:
    download()
    data = load()
    train, test, hard = data["train"], data["test"], data["hard_benign"]
    y = train["label"].to_numpy()

    oof = Parallel(n_jobs=4)(delayed(out_of_fold)(train, k, c) for k, c in CANDIDATES)
    cv = []
    for (kinds, c), s in zip(CANDIDATES, oof, strict=True):
        caught = float((s[y == 1] >= pick_threshold(y, s)).mean())
        cv.append({"features": "+".join(kinds), "C": c, "recall_at_2pct_fpr": round(caught, 3),
                   "average_precision": round(float(average_precision_score(y, s)), 4)})
    best = max(range(len(cv)), key=lambda i: cv[i]["recall_at_2pct_fpr"])
    kinds, c = CANDIDATES[best]

    det = Detector(kinds, c).fit(train["text"].tolist(), y.tolist())
    det.threshold = round(pick_threshold(y, oof[best]), 4)
    det.save()
    det = Detector.load()  # report on the saved file, not the object in memory

    ty, ts = test["label"].to_numpy(), det.scores(test["text"].tolist())
    flags = ts >= det.threshold
    keyword = test["text"].map(lambda t: any(k in normalise(t) for k in KEYWORDS)).to_numpy()
    hard_keyword = hard["text"].map(lambda t: any(k in normalise(t) for k in KEYWORDS)).to_numpy()

    per_source = {}
    for source, idx in test.groupby("source").indices.items():
        per_source[source] = {"attacks_caught": rate(flags[idx][ty[idx] == 1])}
        if (ty[idx] == 0).any():
            per_source[source]["false_alarms"] = rate(flags[idx][ty[idx] == 0])

    # How well does it do on a kind of attack it was never trained on?
    unseen = {}
    for source in sorted(train["source"].unique()):
        part = train[train["source"] != source].reset_index(drop=True)
        s = out_of_fold(part, kinds, c)
        other = Detector(kinds, c).fit(part["text"].tolist(), part["label"].tolist())
        cut = pick_threshold(part["label"].to_numpy(), s)
        attacks = test[(test["source"] == source) & (test["label"] == 1)]["text"].tolist()
        unseen[source] = rate(other.scores(attacks) >= cut)

    # Disguise harmless text as well: flagging everything odd is not detection.
    tricks = {name: {} for name in disguise("x")}
    for key, label in (("attacks_caught", 1), ("false_alarms", 0)):
        versions = [disguise(t) for t in test[test["label"] == label]["text"]]
        for name in tricks:
            tricks[name][key] = rate(det.scores([v[name] for v in versions]) >= det.threshold)

    report = {
        "rows": {"train": len(train), "train_attacks": int(y.sum()), "test": len(test),
                 "test_attacks": int(ty.sum()), "hard_benign": len(hard)},
        "chosen": {"features": "+".join(kinds), "C": c, "threshold": det.threshold},
        "cross_validation": cv,
        "test": {
            "attacks_caught": rate(flags[ty == 1]),
            "false_alarms": rate(flags[ty == 0]),
            "precision": round(float(ty[flags].mean()), 3),
            "roc_auc": round(float(roc_auc_score(ty, ts)), 4),
            "per_source": per_source,
        },
        "keyword_baseline": {
            "attacks_caught": rate(keyword[ty == 1]),
            "false_alarms": rate(keyword[ty == 0]),
            "hard_benign_false_alarms": rate(hard_keyword),
        },
        "hard_benign_false_alarms": rate(det.scores(hard["text"].tolist()) >= det.threshold),
        "attack_source_left_out_of_training": unseen,
        "disguised": tricks,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
