"""Render auditable per-request decisions without any model downloads."""

import csv
import json
import sys
from pathlib import Path

from challenge import cases
from corpus import LABELS
from review_rules import cue
from scenarios import rows


def main():
    results = json.loads(Path("audit-results.json").read_text(encoding="utf-8"))
    models = ["base", "roots", "expanded", "balanced", "lora"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["split", "family", "text", "type", "target", "cue"]
        + models
        + [m + "_guarded" for m in models]
    )
    for split, items in [
        ("v02", [(str(i), *r) for i, r in enumerate(rows(2))]),
        ("challenge", list(cases())),
    ]:
        for i, (family, text, group, y) in enumerate(items):
            labels = [
                LABELS[results[m][split][policy]["predictions"][i]]
                for policy in ("plain", "guarded")
                for m in models
            ]
            writer.writerow([split, family, text, group, LABELS[y], cue(text), *labels])


if __name__ == "__main__":
    main()
