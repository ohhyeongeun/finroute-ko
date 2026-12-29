"""Recheck the frozen denial-guard policy on a third confirmation set.

Policy (denial-selection.json) and pass rule (evaluate_denial.passed) are unchanged.
Run --score once. A second failure means the policy is dropped, not retuned.
"""

import argparse
import json
from pathlib import Path

import evaluate_denial as e
from confirm3 import BANKING, confirm3_cases

SCORES = "recheck-scores.json"
RESULT = "recheck-result.json"


def tests():
    return {"confirm3": list(confirm3_cases())}


def analyze(stored, selection):
    result = e.analyze(stored, selection, tests(), "confirm3")
    # Descriptive split of the out-of-scope errors.
    start = len(tests()["confirm3"]) - 120
    for key in ("current", "chosen"):
        m = result["sets"]["confirm3"][key]
        auto = [p != e.REVIEW for p in m["predictions"][start:]]
        m["outside_banking_auto"] = sum(auto[: len(BANKING)])
        m["outside_general_auto"] = sum(auto[len(BANKING) :])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        # Control: this machine must still reproduce the previous recorded scores.
        old = json.loads(Path(e.SCORES).read_text(encoding="utf-8"))
        selection = json.loads(Path(e.SELECTION).read_text(encoding="utf-8"))
        again = e.score({"confirm2": e.tests()["confirm2"]})
        for key in ("current", "chosen"):
            a, b = (
                e.predict(x, "confirm2", selection)[key].tolist() for x in (old, again)
            )
            if a != b:
                raise ValueError("previous result not reproduced")
        print("control ok")
        Path(SCORES).write_text(json.dumps(e.score(tests())) + "\n", encoding="utf-8")
    result = analyze(
        *(
            json.loads(Path(p).read_text(encoding="utf-8"))
            for p in (SCORES, e.SELECTION)
        )
    )
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    e.show(result)


if __name__ == "__main__":
    main()
