"""Toy balanced Korean retention probe. Six-way classification."""

import json

import torch

from backbone import REV, Backbone, logits
from experiment import Adapter
from pairs import groups

ITEMS = [
    ("사과 두 개에 세 개를 더하면?", "다섯 둘 하나 넷 여섯 셋", 0),
    ("오늘이 월요일이면 모레는?", "월요일 수요일 목요일 금요일 화요일 토요일", 1),
    ("30분 뒤가 4시라면 지금은?", "4시반 3시 3시반 2시 5시 1시", 2),
    ("열두 장을 세 명에게 똑같이 나누면 한 명당 몇 장인가?", "1 2 3 4 5 6", 3),
    ("오전 아홉 시에서 두 시간 뒤는 오전 몇 시인가?", "7 8 9 10 11 12", 4),
    ("가장 작은 수는?", "12 20 18 17 15 3", 5),
    ("빠르다의 반대말은?", "느리다 높다 크다 깊다 얇다 넓다", 0),
    ("도서관에서 주로 빌리는 물건은?", "쌀 책 자동차 의자 전화기 접시", 1),
    ("다음 중 색을 나타내는 말은?", "산 바다 파랑 길 하늘 가방", 2),
    ("우산이 가장 필요한 날씨는?", "맑음 건조 무풍 비 폭염 안개", 3),
    ("다음 중 한글 모음은?", "ㄱ ㄷ ㅂ ㅈ ㅏ ㅎ", 4),
    ("다음 중 과일은?", "접시 지우개 국자 장갑 비누 포도", 5),
    (
        "서연은 민수보다 먼저 왔다. 둘 중 먼저 온 사람은?",
        "서연 민수 지호 나래 하준 수아",
        0,
    ),
    (
        "강아지가 의자 밑에 있다. 강아지는 의자의 어느 쪽에 있는가?",
        "위 아래 왼쪽 앞 뒤 오른쪽",
        1,
    ),
    (
        "준호는 차를 마셨고 수진은 물을 마셨다. 수진이 마신 것은?",
        "차 우유 물 커피 주스 탄산수",
        2,
    ),
    (
        "연필은 필통에 있고 필통은 가방에 있다. 필통이 들어 있는 곳은?",
        "서랍 책상 상자 가방 주머니 옷장",
        3,
    ),
    ("회의는 금요일에서 하루 앞당겨졌다. 바뀐 요일은?", "월 화 수 금 목 토", 4),
    (
        "세 사람이 달린다. 가가 나보다 앞이고 나가 다보다 앞이다. 마지막은?",
        "가 나 라 마 바 다",
        5,
    ),
]


def prompts():
    return [
        q
        + "\n"
        + " ".join(f"{c}. {w}" for c, w in zip("ABCDEF", o.split(), strict=True))
        for q, o, _ in ITEMS
    ]


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    n = Backbone()
    x, h = n.features(
        prompts(), instruction="다음 문제의 정답을 알파벳 하나로 답하세요.\n"
    )
    torch.save((REV, prompts(), x, h, n.scale.clone(), n.head, n.eps), "general.pt")
    rev, ds, fx, fh, scale, head, eps = torch.load("fp.pt", weights_only=True)
    assert rev == REV and ds == [r for g in groups() for r in g]
    m = Adapter()
    report = {}
    for name in ["base", "sft90"]:
        if name == "sft90":
            m.load_state_dict(torch.load("fp_sft90.pt", weights_only=True)["state"])
        report[name] = {}
        for key, a, b, y in [
            ("general", x, h, [i[2] for i in ITEMS]),
            ("finance", fx[-80:-30], fh[-80:-30], [i[1] for i in groups()[2]]),
            ("pairs", fx[-30:], fh[-30:], [i[1] for i in groups()[3]]),
        ]:
            p = logits(m(a, b), scale, head, eps).argmax(1).tolist()
            report[name][key] = {
                "correct": sum(i == j for i, j in zip(y, p, strict=True)),
                "n": len(y),
                "pred": p,
            }
    with open("retention.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
