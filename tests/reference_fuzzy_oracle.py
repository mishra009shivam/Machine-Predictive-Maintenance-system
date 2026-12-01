"""
tests/reference_fuzzy_oracle.py
===============================
Independent test-only Mamdani Fuzzy Inference System oracle.

This module does NOT import or call `src/fuzzy.py` or `src/prediction.py`.
It implements the documented Mamdani fuzzy specification from first principles
using pure Python (`math` / lists) so that production fuzzy outputs can be
verified against an independent mathematical implementation.
"""


def _trap(x: float, a: float, b: float, c: float, d: float) -> float:
    """Pure-Python trapezoidal membership function."""
    if a == b and x == a:
        return 1.0
    if c == d and x == d:
        return 1.0
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def _tri(x: float, a: float, b: float, c: float) -> float:
    """Pure-Python triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def oracle_fuzzify(fault_prob: float, tool_wear_min: float, torque_Nm: float) -> dict:
    """Compute linguistic membership degrees from documented MF parameters."""
    return {
        "fault_prob": {
            "LOW": _trap(fault_prob, 0.00, 0.00, 0.25, 0.50),
            "MEDIUM": _tri(fault_prob, 0.25, 0.50, 0.75),
            "HIGH": _trap(fault_prob, 0.50, 0.75, 1.00, 1.00),
        },
        "tool_wear": {
            "LOW": _trap(tool_wear_min, 0.0, 0.0, 80.0, 140.0),
            "MEDIUM": _tri(tool_wear_min, 80.0, 140.0, 200.0),
            "HIGH": _trap(tool_wear_min, 140.0, 200.0, 260.0, 260.0),
        },
        "torque": {
            "LOW": _trap(torque_Nm, 0.0, 0.0, 20.0, 35.0),
            "MEDIUM": _tri(torque_Nm, 20.0, 42.0, 62.0),
            "HIGH": _trap(torque_Nm, 50.0, 62.0, 80.0, 80.0),
        },
    }


_ORACLE_RULES = [
    (("fault_prob", "LOW"), ("tool_wear", "LOW"), "LOW"),
    (("fault_prob", "LOW"), ("tool_wear", "MEDIUM"), "LOW"),
    (("fault_prob", "LOW"), ("tool_wear", "HIGH"), "MEDIUM"),
    (("fault_prob", "MEDIUM"), ("tool_wear", "LOW"), "LOW"),
    (("fault_prob", "MEDIUM"), ("tool_wear", "MEDIUM"), "MEDIUM"),
    (("fault_prob", "MEDIUM"), ("tool_wear", "HIGH"), "HIGH"),
    (("fault_prob", "HIGH"), ("tool_wear", "LOW"), "MEDIUM"),
    (("fault_prob", "HIGH"), ("tool_wear", "MEDIUM"), "HIGH"),
    (("fault_prob", "HIGH"), ("tool_wear", "HIGH"), "HIGH"),
    (("fault_prob", "HIGH"), ("torque", "HIGH"), "HIGH"),
    (("fault_prob", "MEDIUM"), ("torque", "HIGH"), "MEDIUM"),
]


def _output_mf(level: str, s: float) -> float:
    if level == "LOW":
        return _trap(s, 0.0, 0.0, 20.0, 40.0)
    if level == "MEDIUM":
        return _tri(s, 25.0, 50.0, 75.0)
    if level == "HIGH":
        return _trap(s, 60.0, 80.0, 100.0, 100.0)
    raise ValueError(f"Unknown output level: {level}")


def oracle_evaluate(fault_prob: float, tool_wear_min: float, torque_Nm: float) -> dict:
    """
    Independent Mamdani inference + 1,000-point Centroid defuzzification.
    """
    m = oracle_fuzzify(fault_prob, tool_wear_min, torque_Nm)

    fired = []
    for idx, ((v1, l1), (v2, l2), consequent) in enumerate(_ORACLE_RULES, start=1):
        strength = min(m[v1][l1], m[v2][l2])
        if strength > 0.0:
            fired.append({"rule": idx, "strength": strength, "consequent": consequent})

    if not fired:
        severity = 50.0
    else:
        n_pts = 1000
        num = 0.0
        den = 0.0
        for i in range(n_pts):
            s = 100.0 * i / (n_pts - 1)
            agg = 0.0
            for r in fired:
                clipped = min(_output_mf(r["consequent"], s), r["strength"])
                if clipped > agg:
                    agg = clipped
            num += s * agg
            den += agg
        severity = 50.0 if den < 1e-10 else (num / den)

    if severity >= 78.0:
        priority = "URGENT"
    elif severity >= 60.0:
        priority = "HIGH"
    elif severity >= 33.0:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return {
        "memberships": m,
        "fired_rules": fired,
        "severity_index": severity,
        "priority": priority,
    }

