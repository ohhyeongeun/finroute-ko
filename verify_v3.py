"""Replay seed 7 single-item routing against cached batch decisions."""

import json

from corpus import LABELS
from pairs import groups
from predict_v3 import GuardedRouter


def main():
    with open("v3.json", encoding="utf-8") as f:
        expected = json.load(f)["fp_7"]["sft90"]["guard"]["predictions"][50:]
    router = GuardedRouter(policy="v03")
    errors = []
    pairs = groups()[-1]
    assert len(expected) == len(pairs) == 30
    for i, (text, _) in enumerate(pairs):
        predicted, reason = router.route(text)
        if predicted != LABELS[expected[i]]:
            errors.append((i, predicted, reason, LABELS[expected[i]]))
    if errors:
        raise RuntimeError(errors)
    print("30/30 routing decisions agree")


if __name__ == "__main__":
    main()
