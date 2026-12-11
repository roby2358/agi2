"""Pure-Python statistical randomness test suite for uint32 PRNG streams.

Implements:
  1. Monobit Frequency Test (NIST SP 800-22 §2.1)
  2. Runs Test (NIST SP 800-22 §2.3)
  3. Hex Nibble Uniformity (chi-squared, df=15)
  4. Byte Uniformity (chi-squared, df=255)
  5. Lag-1 Serial Autocorrelation
  6. Monte Carlo Pi Estimation
  7. Unique State / Collision Check
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

TWO32 = float(1 << 32)


def _gamma_p_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series expansion (for x < a + 1)."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(500):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-13:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_q_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via Lentz continued fraction (x >= a + 1)."""
    gln = math.lgamma(a)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(chi2_stat: float, df: int) -> float:
    """Upper-tail p-value P(Chi2_df >= chi2_stat)."""
    if chi2_stat <= 0.0:
        return 1.0
    a = df / 2.0
    x = chi2_stat / 2.0
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p_series(a, x)))
    return max(0.0, min(1.0, _gamma_q_cf(a, x)))


def run_stats_suite(states: Sequence[int], alpha: float = 0.01) -> Dict[str, Dict[str, float | bool]]:
    """Run all statistical randomness tests on a sequence of uint32 values."""
    n = len(states)
    if n < 2:
        raise ValueError("Need at least 2 uint32 states to run statistical tests.")

    # 1. Monobit & 2. Runs on the 32*n bitstream (MSB to LSB per state)
    total_bits = 32 * n
    ones = 0
    runs = 1
    prev_bit = (int(states[0]) >> 31) & 1
    for idx, val in enumerate(states):
        v = int(val) & 0xFFFFFFFF
        ones += v.bit_count()
        for shift in range(31, -1, -1):
            b = (v >> shift) & 1
            if not (idx == 0 and shift == 31):
                if b != prev_bit:
                    runs += 1
                    prev_bit = b

    pi_hat = ones / total_bits
    s_obs = abs(2 * ones - total_bits) / math.sqrt(total_bits)
    monobit_p = math.erfc(s_obs / math.sqrt(2.0))

    # NIST Runs test precondition: |pi_hat - 0.5| < 2 / sqrt(total_bits)
    tau = 2.0 / math.sqrt(total_bits)
    if abs(pi_hat - 0.5) >= tau or pi_hat in (0.0, 1.0):
        runs_p = 0.0
    else:
        denom = 2.0 * math.sqrt(2.0 * total_bits) * pi_hat * (1.0 - pi_hat)
        runs_p = math.erfc(abs(runs - 2.0 * total_bits * pi_hat * (1.0 - pi_hat)) / denom)

    # 3. Hex nibble chi-squared (df = 15)
    nib_counts = [0] * 16
    for val in states:
        v = int(val) & 0xFFFFFFFF
        for shift in range(0, 32, 4):
            nib_counts[(v >> shift) & 0xF] += 1
    nib_expected = (8 * n) / 16.0
    nib_chi2 = sum((c - nib_expected) ** 2 / nib_expected for c in nib_counts)
    nib_p = chi2_sf(nib_chi2, df=15)

    # 4. Byte chi-squared (df = 255)
    byte_counts = [0] * 256
    for val in states:
        v = int(val) & 0xFFFFFFFF
        for shift in range(0, 32, 8):
            byte_counts[(v >> shift) & 0xFF] += 1
    byte_expected = (4 * n) / 256.0
    byte_chi2 = sum((c - byte_expected) ** 2 / byte_expected for c in byte_counts)
    byte_p = chi2_sf(byte_chi2, df=255)

    # 5. Lag-1 serial autocorrelation on u_i = x_i / 2^32
    us = [(int(v) & 0xFFFFFFFF) / TWO32 for v in states]
    mean_u = sum(us) / n
    var_u = sum((u - mean_u) ** 2 for u in us)
    if var_u == 0.0:
        autocorr = 1.0
    else:
        cov1 = sum((us[i] - mean_u) * (us[i + 1] - mean_u) for i in range(n - 1))
        autocorr = cov1 / var_u
    autocorr_bound = 3.0 / math.sqrt(n)

    # 6. Monte Carlo Pi estimation from pairs (u_{2i}, u_{2i+1})
    n_pairs = n // 2
    inside = 0
    for i in range(n_pairs):
        x, y = us[2 * i], us[2 * i + 1]
        if x * x + y * y <= 1.0:
            inside += 1
    pi_est = 4.0 * inside / max(1, n_pairs)
    pi_err = abs(pi_est - math.pi)

    # 7. Unique states / collisions
    unique_count = len(set(int(v) & 0xFFFFFFFF for v in states))
    unique_ratio = unique_count / n

    return {
        "monobit": {
            "ones_frac": pi_hat,
            "z_score": s_obs,
            "p_value": monobit_p,
            "pass": monobit_p >= alpha,
        },
        "runs": {
            "runs": float(runs),
            "expected": 2.0 * total_bits * pi_hat * (1.0 - pi_hat),
            "p_value": runs_p,
            "pass": runs_p >= alpha,
        },
        "nibble_chi2": {
            "chi2": nib_chi2,
            "df": 15.0,
            "p_value": nib_p,
            "pass": nib_p >= alpha,
        },
        "byte_chi2": {
            "chi2": byte_chi2,
            "df": 255.0,
            "p_value": byte_p,
            "pass": byte_p >= alpha,
        },
        "lag1_autocorr": {
            "r1": autocorr,
            "bound": autocorr_bound,
            "pass": abs(autocorr) < autocorr_bound,
        },
        "monte_carlo_pi": {
            "pi_est": pi_est,
            "abs_err": pi_err,
            "n_pairs": float(n_pairs),
            "pass": pi_err < 0.15,
        },
        "uniqueness": {
            "unique": float(unique_count),
            "total": float(n),
            "ratio": unique_ratio,
            "pass": unique_ratio >= 0.999,
        },
    }


def format_stats_report(name: str, stats: Dict[str, Dict[str, float | bool]]) -> str:
    """Format a compact, human-readable summary of statistical test results."""
    def badge(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    lines = [f"Statistical Randomness Report: {name}"]
    m = stats["monobit"]
    lines.append(
        f"  Monobit frequency : ones={m['ones_frac']:.4f}  p={m['p_value']:.4f}  [{badge(bool(m['pass']))}]"
    )
    r = stats["runs"]
    lines.append(
        f"  Runs test         : runs={int(r['runs'])} (exp {r['expected']:.1f})  p={r['p_value']:.4f}  [{badge(bool(r['pass']))}]"
    )
    nc = stats["nibble_chi2"]
    lines.append(
        f"  Nibble chi2 (df15): chi2={nc['chi2']:6.2f}  p={nc['p_value']:.4f}  [{badge(bool(nc['pass']))}]"
    )
    bc = stats["byte_chi2"]
    lines.append(
        f"  Byte chi2 (df255) : chi2={bc['chi2']:6.2f}  p={bc['p_value']:.4f}  [{badge(bool(bc['pass']))}]"
    )
    ac = stats["lag1_autocorr"]
    lines.append(
        f"  Lag-1 autocorr    : r1={ac['r1']:+.4f} (|r1|<{ac['bound']:.4f})  [{badge(bool(ac['pass']))}]"
    )
    mc = stats["monte_carlo_pi"]
    lines.append(
        f"  Monte Carlo pi    : est={mc['pi_est']:.4f} (err={mc['abs_err']:.4f})  [{badge(bool(mc['pass']))}]"
    )
    uq = stats["uniqueness"]
    lines.append(
        f"  Unique uint32s    : {int(uq['unique'])}/{int(uq['total'])} ({uq['ratio'] * 100:.2f}%)  [{badge(bool(uq['pass']))}]"
    )
    passed = sum(1 for v in stats.values() if v["pass"])
    lines.append(f"  Summary           : {passed}/{len(stats)} tests passed")
    return "\n".join(lines)
