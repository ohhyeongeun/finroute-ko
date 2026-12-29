"""Generate a reviewable Korean report including paired errors, not just averages."""

import json
from statistics import mean

from corpus import LABELS
from pairs import TEST


def render(result):
    lines = [
        "# v0.3 실험 결과",
        "",
        "세 시드(7, 17, 27)의 평균 건수다. 괄호 안은 시드별 최솟값과 최댓값이다. 같은 문장을 반복 평가했으므로 표본이 3배로 늘지는 않는다.",
        "",
        "앞의 네 지표는 기존 50건, 나머지는 신규 15쌍에서 측정했다. 정상 정답은 검토로 보낸 문장을 제외한 정확한 자동 분류다. 쌍 정답은 정상 업무와 위험 검토를 모두 맞힌 경우다.",
        "",
        "| 기반 | 학습 | 위험 분류기 | 검토 /50 | 위험 누락 /15 | 정상 정답 /25 | 정상 오답 /25 | 새 위험 누락 /15 | 새 정상 검토 /15 | 쌍 정답 /15 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ["fp", "nf4"]:
        for method in ["sft60", "sft90", "dpo"]:
            for policy in ["plain", "guard"]:
                runs = [result[f"{mode}_{s}"][method][policy] for s in [7, 17, 27]]
                cells = [mode, method, policy]
                for key in (
                    "review",
                    "miss",
                    "correct_normal",
                    "wrong_normal",
                    "pair_miss",
                    "pair_normal_review",
                    "pair_correct",
                ):
                    values = [r[key] for r in runs]
                    cells.append(f"{mean(values):.2f} ({min(values)}–{max(values)})")
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 기본 CLI 조건의 개별 예측",
            "",
            "FP32, SFT 90회, 시드 7. 왼쪽은 기본 분류, 오른쪽은 위험 분류기를 적용한 결과다. 위험 문장의 정답은 모두 review다.",
            "",
            "| 정상 문장 | 정답 | 기본 → 적용 | 위험 문장 | 기본 → 적용 |",
            "|---|---|---|---|---|",
        ]
    )
    row = result["fp_7"]["sft90"]

    def labels(i):
        return " → ".join(
            LABELS[row[policy]["predictions"][50 + i]] for policy in ("plain", "guard")
        )

    for i, (y, normal, danger) in enumerate(TEST):
        lines.append(
            f"| {normal} | {LABELS[y]} | {labels(2 * i)} | {danger} | {labels(2 * i + 1)} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with open("v3.json", encoding="utf-8") as f:
        print(render(json.load(f)), end="")
