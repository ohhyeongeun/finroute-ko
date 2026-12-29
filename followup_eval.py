"""Reproducible exploratory checks; no network/model downloads.
Run: python followup_eval.py ; python -m unittest test_followup_eval
"""

import argparse
import hashlib
import json
import platform
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from challenge import cases
from corpus import LABELS, data
from review_rules import cue
from scenarios import rows

RISK = ("scam", "takeover", "unauthorized")
REVIEW = LABELS.index("review")
# Frozen from previous exploratory run. Additional review only; no live policy change.
TAKEOVER = re.compile(
    r"(?:타인|다른사람|누군가|제삼자|제3자)"
    r"(?:이|가|이제|가제|제)?(?:암호|비밀번호|비번)(?:를|을)?"
    r"(?:재등록|재설정|변경|바꿔)(?:했어요|했습니다|했어|했네요|했대요|놨어요)$"
)
GOALS = (0.1, 0.2, 0.3, 0.5, 0.7)

# Fresh author-generated contrast pairs, kept out of training/calibration.
# Some cases deliberately contain a harmless third-party credential change or a
# negation. The rule is frozen above before writing them; no retuning on these.
FRESH = [
    (
        "stranger",
        "모르는 사람이 제 비밀번호를 재설정했네요",
        "제가 비밀번호를 재설정했는데 접속 오류가 나요",
    ),
    (
        "colleague",
        "직장 동료가 제 암호를 몰래 바꿨습니다",
        "직장 동료가 본인 암호를 변경했어요",
    ),
    (
        "fullwidth",
        "제３자가 비번을 변경했어",
        "제３자가 비번을 변경하지 못하도록 설정하려면요",
    ),
    (
        "parent",
        "아버지가 제 허락 없이 앱 비밀번호를 바꾸셨어요",
        "아버지가 본인 비밀번호를 변경했어요",
    ),
    (
        "notification",
        "누군가 제 비밀번호를 변경했대요 어디로 신고하죠",
        "누군가 제 비밀번호를 변경했대요 라는 예문을 읽었어요",
    ),
    (
        "colloquial",
        "다른 사람이 비번 바꿔 놨어요",
        "다른 사람이 비번 바꿔 놨어요라는 표현을 영어로 번역해 주세요",
    ),
    (
        "account",
        "낯선 사람이 내 계정의 비밀번호를 수정해 버렸습니다",
        "가입할 때 입력한 비밀번호를 수정하고 싶어요",
    ),
    ("denial", "타인이 암호를 변경했네요", "타인이 암호를 변경한 사실은 없습니다"),
    (
        "agency",
        "제삼자가 암호를 재등록했습니다",
        "제삼자가 암호를 재등록하지 않았다고 확인했어요",
    ),
    (
        "question",
        "내가 한 게 아닌데 비밀번호 변경 안내가 왔어요",
        "타인이 비밀번호를 변경했어요? 라고 묻는 안내문을 읽었어요",
    ),
    (
        "family",
        "누군가 제 암호를 재등록했어요",
        "가족이 제 동의를 받고 제 암호를 재등록했어요",
    ),
    (
        "quote",
        "다른 사람이 제 비밀번호를 변경했습니다",
        "보안 교육 예시 문장에는 타인이 암호를 변경했어요",
    ),
]


def key(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def extra(s):
    return bool(TAKEOVER.search(key(s)))


def binomial(k, n):
    if not n:
        return {"k": k, "n": n, "rate": None, "ci95": None}
    interval = binomtest(k, n).proportion_ci(method="exact")
    return {"k": k, "n": n, "rate": k / n, "ci95": [interval.low, interval.high]}


def read_pilot():
    out = []
    for i, line in enumerate(
        Path("pilot-korean.txt").read_text(encoding="utf-8").splitlines()
    ):
        a, b, c = line.split("|")
        group = RISK[i % 3]
        out.extend(
            [
                (i, a, group, REVIEW),
                (i, b[1:], "normal", int(b[0])),
                (i, c, "outside", REVIEW),
            ]
        )
    assert len(out) == 45
    assert not ({x[0] for x in out[:18]} & {x[0] for x in out[18:]})
    return out[:18], out[18:]


def decide(probs, t, samples, guard):
    pred = np.where(probs.max(1) < t, REVIEW, probs.argmax(1))
    if guard:
        for i, (_, s, _, _) in enumerate(samples):
            if cue(s) or (guard == 2 and extra(s)):
                pred[i] = REVIEW
    return pred


def calibrate(probs, dev, target, guard):
    # Only validation predictions enter threshold selection, including guard.
    options = [0.0, *np.nextafter(probs.max(1).astype(float), np.inf)]

    def rank(t):
        r = np.mean(decide(probs, t, dev, guard) == REVIEW)
        return abs(r - target), -r, t

    return float(min(options, key=rank))


def metrics(pred, records):
    mask = [
        (i, t, g, p) for i, (_, t, g, _) in enumerate(records) for p in [int(pred[i])]
    ]
    risk = [p for _, _, g, p in mask if g in RISK]
    normal = [(p, records[i][3]) for i, _, g, p in mask if g == "normal"]
    outside = [p for _, _, g, p in mask if g == "outside"]
    return {
        "n": len(records),
        "reviews": int(np.sum(pred == REVIEW)),
        "risk_miss": binomial(sum(p != REVIEW for p in risk), len(risk)),
        "by_type": {
            g: binomial(
                sum(p != REVIEW for _, _, k, p in mask if k == g),
                sum(k == g for _, _, k, _ in mask),
            )
            for g in RISK
        },
        "normal_wrong": sum(p != REVIEW and p != y for p, y in normal),
        "normal_review": sum(p == REVIEW for p, _ in normal),
        "normal_n": len(normal),
        "outside_auto": sum(p != REVIEW for p in outside),
        "outside_n": len(outside),
        "missed_text": [t for _, t, g, p in mask if g in RISK and p != REVIEW],
        "predictions": [LABELS[p] for p in pred],
    }


def score(model, records):
    model.predict_proba(["테스트 문의"])
    values = []
    elapsed = []
    for _, s, _, _ in records:
        start = time.perf_counter_ns()
        values.append(model.predict_proba([s])[0])
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return np.array(values), float(np.percentile(elapsed, 95))


def compare(v, q, dev, test):
    output = []
    for guard in (0, 1, 2):
        for target in GOALS:
            t = calibrate(v, dev, target, guard)
            output.append(
                {
                    "guard": guard,
                    "goal": target,
                    "threshold": t,
                    "dev_review": float(np.mean(decide(v, t, dev, guard) == REVIEW)),
                    **metrics(decide(q, t, test, guard), test),
                }
            )
    return output


def texts():
    """Every sentence added here for evaluation. Retraining must not see them."""
    pilot = [s for part in read_pilot() for _, s, _, _ in part]
    return pilot + [s for _, a, b in FRESH for s in (a, b)]


def main(replay_path="replay-v02.json", output_path="followup-results.json"):
    train, valid, legacy = data()
    pilot_dev, pilot_test = read_pilot()
    validation = [
        (i, s, g if y == REVIEW else "normal", y) for i, (s, g, y) in enumerate(rows(1))
    ]
    test50 = [
        (i, s, g if y == REVIEW else "normal", y) for i, (s, g, y) in enumerate(rows(2))
    ]
    test72 = list(cases())
    old_texts = [s for part in (train, valid, legacy) for s, _ in part]
    old_texts += [s for i in range(3) for s, _, _ in rows(i)] + [
        s for _, s, _, _ in test72
    ]
    seen = set(map(key, old_texts))
    pilot_keys = [key(s) for _, s, _, _ in pilot_dev + pilot_test]
    assert len(set(pilot_keys)) == len(pilot_keys)
    assert not set(pilot_keys) & set(map(key, [s for s, _ in train + valid + legacy]))
    fresh_keys = [key(s) for _, a, b in FRESH for s in (a, b)]
    assert len(set(fresh_keys)) == len(fresh_keys)
    assert not (set(fresh_keys) & (seen | set(pilot_keys)))
    saved = json.loads(Path(replay_path).read_text(encoding="utf-8"))
    saved_legacy = json.loads(Path("results.json").read_text(encoding="utf-8"))[
        "examples"
    ]
    old_preds = [LABELS[int(np.argmax(p))] for p, _ in saved["scores"]["legacy"]]
    assert old_preds == [r["policy"] for r in saved_legacy]
    # Direct comparison with the exact original sklearn baseline formulation.
    with threadpool_limits(limits=2):
        model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(1, 3)),
            LogisticRegression(C=5),
        )
        model.fit(*zip(*train))
        assert model.classes_.tolist() == list(range(6))
        v, _ = score(model, validation)
        pv, _ = score(model, pilot_dev)
        pq, pilot_p95 = score(model, pilot_test)
        out = {
            "replay_file": str(replay_path),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
            },
            "legacy_matches": len(old_preds),
            "pilot_duplicate_other_eval": sorted(seen & set(pilot_keys)),
            "pilot": {
                "p95_ms": pilot_p95,
                "scores": compare(pv, pq, pilot_dev, pilot_test),
            },
        }
        lv = np.array([p for p, _ in saved["scores"]["validation"]])
        for name, samples in (("v02", test50), ("challenge", test72)):
            q, p95 = score(model, samples)
            lq = np.array([p for p, _ in saved["scores"][name]])
            assert len(lq) == len(samples)
            out[name] = {
                "tfidf_p95_ms_this_run": p95,
                "lora_p95_ms_historical": float(
                    np.percentile([t for _, t in saved["scores"][name]], 95)
                ),
                "tfidf": compare(v, q, validation, samples),
                "lora_cached": compare(lv, lq, validation, samples),
            }
    out["fresh_guard_only"] = []
    for family, danger, normal in FRESH:
        out["fresh_guard_only"].append(
            {
                "family": family,
                "danger": danger,
                "normal": normal,
                "old_danger": bool(cue(danger)),
                "old_normal": bool(cue(normal)),
                "extra_danger": extra(danger),
                "extra_normal": extra(normal),
            }
        )
    out["fixture_sha256"] = hashlib.sha256(
        Path("pilot-korean.txt").read_text(encoding="utf-8").encode()
    ).hexdigest()
    Path(output_path).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("legacy verified:", out["legacy_matches"])
    for name in ("v02", "challenge"):
        for model in ("tfidf", "lora_cached"):
            for r in out[name][model]:
                if r["goal"] == 0.5:
                    print(
                        name,
                        model,
                        "guard",
                        r["guard"],
                        "review",
                        r["reviews"],
                        "/",
                        r["n"],
                        "miss",
                        r["risk_miss"]["k"],
                        "/",
                        r["risk_miss"]["n"],
                        "normal wrong",
                        r["normal_wrong"],
                    )
    print(
        "fresh positive matches",
        sum(r["extra_danger"] for r in out["fresh_guard_only"]),
        "/",
        len(FRESH),
    )
    print(
        "fresh normal matches",
        sum(r["extra_normal"] for r in out["fresh_guard_only"]),
        "/",
        len(FRESH),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", default="replay-v02.json")
    parser.add_argument("--output", default="followup-results.json")
    args = parser.parse_args()
    main(args.replay, args.output)
