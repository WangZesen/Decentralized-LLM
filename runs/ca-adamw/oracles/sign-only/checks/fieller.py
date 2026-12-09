"""Check Fieller's reported sets against direct paired t-test inversion on seeded scenarios."""

import numpy as np
from scipy.stats import t as student

from report_ca_sign import fieller


def accepted(x: np.ndarray, y: np.ndarray, r: float):
    difference = x - r * y
    margin = student.ppf(0.975, len(x) - 1) * difference.std(ddof=1) / np.sqrt(len(x))
    return abs(difference.mean()) <= margin + 1e-14


def in_set(out: dict, r: float):
    value = 100 * r
    lo, hi = out["lo_pct"], out["hi_pct"]
    match out["confidence_set"]:
        case "bounded":
            return lo <= value <= hi
        case "exterior":
            return value <= lo or value >= hi
        case "all real":
            return True
        case "empty":
            return False
        case "left ray":
            return value <= hi
        case "right ray":
            return value >= lo
        case _:
            raise ValueError(out)


if __name__ == "__main__":
    rng = np.random.default_rng(11673)
    observed = set()
    count = 0
    for n in (16, 32):
        for size in (0.0, 0.02, 1.0):
            for shift in (-0.6, 0.0, 0.8, 1.3):
                y = rng.normal(size=n)
                y = y - y.mean() + size
                x = 0.6 * y + rng.normal(scale=0.13, size=n) + shift
                out = fieller(x, y)
                observed.add(out["confidence_set"])
                for ratio in np.linspace(-6, 6, 241):
                    assert in_set(out, float(ratio)) == accepted(x, y, float(ratio))
                    count += 1
                for endpoint in ("lo_pct", "hi_pct"):
                    if out[endpoint] is not None:
                        diff = x - y * (out[endpoint] / 100)
                        stat = abs(diff.mean()) / (diff.std(ddof=1) / np.sqrt(n))
                        np.testing.assert_allclose(stat, student.ppf(0.975, n - 1), rtol=1e-9)
    assert {"bounded", "exterior", "all real"} <= observed
    assert fieller(np.zeros(16), np.ones(16))["hi_pct"] == 0
    assert fieller(np.array([1.0, np.nan]), np.ones(2))["confidence_set"] == "insufficient"
    print(f"{count} direct paired-test decisions verified across 24 seeded scenarios.")
