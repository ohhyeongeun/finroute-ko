"""Routing policies shared by evaluation, the CPU router, vLLM and the release gate."""

import json
from numbers import Real
from pathlib import Path

import numpy as np

from corpus import LABELS
from denial import DENIAL
from pairs import TRAIN, flatten, groups
from scenarios import RISK, rows
from select_policy import guard, linear

REVIEW = LABELS.index("review")
SELECTION = "denial-selection.json"


def guard_rows(extra=()):
    base = [(s, k in RISK) for s, k, _ in rows(0)]
    return base + [(s, y == REVIEW) for s, y in flatten([*TRAIN, *extra])]


def probability_threshold(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"invalid {name}")
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid {name}")
    return float(value)


def probabilities(values, n, classes):
    p = np.asarray(values, dtype=float)
    if (p.shape != (n, classes) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5)):
        raise ValueError("invalid model probabilities")
    return p


class Policy:
    """Risk guard first, then a confidence cutoff on LoRA or averaged probabilities."""

    def __init__(self, threshold, risk_threshold, guard, linear=None):
        self.threshold = probability_threshold(threshold, "threshold")
        self.risk_threshold = probability_threshold(risk_threshold, "risk_threshold")
        self.guard = guard
        self.linear = linear

    def risky(self, texts):
        cutoff = probability_threshold(self.risk_threshold, "risk_threshold")
        return probabilities(self.guard.predict_proba(texts), len(texts), 2)[:, 1] >= cutoff

    def score(self, texts, lora):
        p = probabilities(lora, len(texts), len(LABELS))
        return p if self.linear is None else (p + probabilities(
            self.linear.predict_proba(texts), len(texts), len(LABELS)
        )) / 2

    def classify(self, text, lora):
        """Route one text that already passed the risk guard."""
        p = self.score([text], [lora])[0]
        if p.max() < probability_threshold(self.threshold, "threshold"):
            return "review", "uncertain"
        return LABELS[int(p.argmax())], "model"

    def predict(self, texts, lora):
        p = self.score(texts, lora)
        pred = np.where(p.max(1) < probability_threshold(self.threshold, "threshold"), REVIEW, p.argmax(1))
        return np.where(self.risky(texts), REVIEW, pred)


def v03(checkpoint):
    """Original v0.3 policy. Kept so that earlier records stay reproducible."""
    return Policy(
        checkpoint["threshold"],
        checkpoint["risk_threshold"],
        guard(*zip(*guard_rows())),
    )


def denial():
    """Policy from RISK-DENIAL.md that passed RECHECK.md. Evaluated with fp_sft90 only."""
    selection = json.loads(Path(SELECTION).read_text(encoding="utf-8"))
    if selection["chosen"] != "guard_blend":
        raise ValueError("unsupported selection")
    chosen = selection["candidates"]["guard_blend"]
    return Policy(
        chosen["threshold"],
        chosen["risk_threshold"],
        guard(*zip(*guard_rows(DENIAL))),
        linear(*zip(*groups()[0] + flatten(DENIAL))),
    )
