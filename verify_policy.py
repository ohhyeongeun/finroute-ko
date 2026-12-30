"""Route the confirmation sets end to end with the real model and the default policy."""

import json
from pathlib import Path

from confirm2 import confirm2_cases
from confirm3 import confirm3_cases
from corpus import LABELS
from predict_v3 import GuardedRouter


def main():
    router = GuardedRouter()
    errors, total = [], 0
    for path, name, cases in (
        ("denial-result.json", "confirm2", confirm2_cases()),
        ("recheck-result.json", "confirm3", confirm3_cases()),
    ):
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = result["sets"][name]["chosen"]["predictions"]
        for (_, text, _, _), want in zip(cases, expected, strict=True):
            got, reason = router.route(text)
            total += 1
            if got != LABELS[want]:
                errors.append((name, text, got, reason, LABELS[want]))
    if errors:
        raise RuntimeError(errors)
    print(f"{total}/{total} routing decisions agree")


if __name__ == "__main__":
    main()
