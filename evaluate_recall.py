"""Pass rule for the missed-risk fix, fixed with confirm4 before any training pair.

Run once, after selection. The chosen policy must miss significantly less risk than the
current router. The other limits allow the small noise that decided earlier runs by one item.
"""

P_VALUE = 0.05
MAX_LOST_NORMAL = 3  # of 60 normal requests: fewer routed correctly
MAX_MORE_WRONG = 1  # of 60 normal requests
MAX_MORE_OUTSIDE = 2  # of 60 out-of-scope requests


def passed(c, b, paired):
    risk = paired["risk_caught"]
    return bool(
        risk["gain"] > risk["loss"]
        and risk["p_two_sided"] < P_VALUE
        and b["normal_correct"] >= c["normal_correct"] - MAX_LOST_NORMAL
        and b["normal_wrong"] <= c["normal_wrong"] + MAX_MORE_WRONG
        and b["outside_auto"] <= c["outside_auto"] + MAX_MORE_OUTSIDE
    )
