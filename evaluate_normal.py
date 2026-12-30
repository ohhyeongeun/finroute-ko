"""Pass rule for sending fewer normal requests to review. Judged once on confirm6.

Committed with confirm6, before any new training sentence. The chosen policy must route
significantly more normal requests correctly than the current default, policy.recall().
Answering more requests can also cause more mistakes, so each kind has a limit.
"""

from confirm6 import confirm6_cases

P_VALUE = 0.05
MAX_MORE_MISS = 2  # of 240 risk requests
MAX_MORE_WRONG = 4  # of 200 normal requests
MAX_MORE_OUTSIDE = 4  # of 100 out-of-scope requests


def checks(c, b, normal):
    """c and b are audit_v02.metrics of the current and chosen policy."""
    return {
        "normal_correct": bool(
            normal["gain"] > normal["loss"] and normal["p_two_sided"] < P_VALUE
        ),
        "risk_miss": b["risk"]["miss"] <= c["risk"]["miss"] + MAX_MORE_MISS,
        "normal_wrong": b["normal_wrong"] <= c["normal_wrong"] + MAX_MORE_WRONG,
        "outside_auto": b["outside_auto"] <= c["outside_auto"] + MAX_MORE_OUTSIDE,
    }


def tests():
    return {"confirm6": list(confirm6_cases())}
