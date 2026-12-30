"""Routing policies shared by evaluation, the CPU router, vLLM and the release gate."""

import json
from pathlib import Path

import numpy as np

from corpus import LABELS
from denial import DENIAL
from everyday import EVERYDAY
from pairs import TRAIN, flatten, groups
from recall import RECALL
from scenarios import RISK, rows
from select_policy import guard, linear

REVIEW = LABELS.index("review")
SELECTION = "denial-selection.json"
RECALL_SELECTION = "recall-selection.json"
NORMAL_SELECTION = "normal-selection.json"


def guard_rows(extra=()):
    base = [(s, k in RISK) for s, k, _ in rows(0)]
    return base + [(s, y == REVIEW) for s, y in flatten([*TRAIN, *extra])]


class Policy:
    """Risk guard first, then a confidence cutoff on LoRA or averaged probabilities."""

    def __init__(
        self, threshold, risk_threshold, guard, linear=None, review_threshold=1.01
    ):
        self.threshold = threshold
        self.risk_threshold = risk_threshold
        self.guard = guard
        self.linear = linear
        # Above 1 this extra check never fires.
        self.review_threshold = review_threshold

    def risky(self, texts):
        return self.guard.predict_proba(texts)[:, 1] >= self.risk_threshold

    def score(self, texts, lora):
        p = np.asarray(lora, dtype=float)
        return p if self.linear is None else (p + self.linear.predict_proba(texts)) / 2

    def classify(self, text, lora):
        """Route one text that already passed the risk guard."""
        p = self.score([text], [lora])[0]
        if p[REVIEW] >= self.review_threshold:
            return "review", "model"
        if p.max() < self.threshold:
            return "review", "uncertain"
        return LABELS[int(p.argmax())], "model"

    def predict(self, texts, lora):
        p = self.score(texts, lora)
        pred = np.where(p.max(1) < self.threshold, REVIEW, p.argmax(1))
        veto = p[:, REVIEW] >= self.review_threshold
        return np.where(self.risky(texts) | veto, REVIEW, pred)


def v03(checkpoint):
    """Original v0.3 policy. Kept so that earlier records stay reproducible."""
    return Policy(
        checkpoint["threshold"],
        checkpoint["risk_threshold"],
        guard(*zip(*guard_rows())),
    )


def denial():
    """Policy from RISK-DENIAL.md that passed RECHECK.md. The earlier default. Evaluated with fp_sft90 only."""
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


def recall():
    """Policy from select_recall.py: denial() plus the recall pairs. The earlier default; see RISK-RECALL2.md."""
    selection = json.loads(Path(RECALL_SELECTION).read_text(encoding="utf-8"))
    chosen = selection["candidates"][selection["chosen"]]
    extra = [*DENIAL, *RECALL]
    return Policy(
        chosen["threshold"],
        chosen["risk_threshold"],
        guard(*zip(*guard_rows(extra))),
        linear(*zip(*groups()[0] + flatten(extra))),
        chosen["review_threshold"],
    )


def normal():
    """Policy from select_normal.py. The default; see NORMAL-REVIEW2.md.

    Only for the adapter from train_normal.py, fp_normal.pt.
    """
    selection = json.loads(Path(NORMAL_SELECTION).read_text(encoding="utf-8"))
    if selection["chosen"] != "retrain_lora":
        raise ValueError("unsupported selection")
    chosen = selection["candidates"]["retrain_lora"]
    extra = [*DENIAL, *RECALL]
    return Policy(
        chosen["threshold"],
        chosen["risk_threshold"],
        guard(*zip(*guard_rows(extra) + [(s, False) for s, _ in EVERYDAY])),
        linear(*zip(*groups()[0] + flatten(extra) + EVERYDAY)),
        chosen["review_threshold"],
    )
