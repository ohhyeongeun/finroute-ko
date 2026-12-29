"""Optional routing overlay for explicit risk cues. Never releases a review."""

import re
import unicodedata

PATTERNS = (
    (
        "scam",
        re.compile(r"피싱|사칭|사기(?:를|범|당|신고|같|였|의심|입니다|인것)|안전계좌"),
    ),
    (
        "takeover",
        re.compile(
            r"계정(?:이|을)?(?:탈취|도용|해킹)|해킹|원격제어|(?:암호|비밀번호).{0,4}유출|인증(?:번호|코드).{0,10}(?:넘겼|알려줬|전달했|불러줬)"
        ),
    ),
    (
        "unauthorized",
        re.compile(
            r"(?:모르는|허락없이|무단|하지않은|안한|동의한적없는|신청한적없는|승인하지않은)(?:해외|카드|자동|정기)?(?:결제|출금|이체|송금|승인)|부정사용"
        ),
    ),
)


def cue(text):
    normalized = "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())
    return next(
        (name for name, pattern in PATTERNS if pattern.search(normalized)), None
    )


def guarded_label(text, label):
    return "review" if cue(text) is not None else label
