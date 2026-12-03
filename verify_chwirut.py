"""Reproduce the frozen Chwirut2 hold-out protocol with an INDEPENDENT solver.

This is a cross-implementation check (SID R5 dual-channel): the repo's
`validation/chwirut-holdout.json` was produced with scipy.optimize.curve_fit.
Here we re-implement Levenberg-Marquardt from scratch in pure stdlib, verify
it reproduces the NIST certified parameters (known-answer), then re-run the
pre-registered train x<5.0 / holdout x>=5.0 split, the two baselines and the
decision gate independently.

No third-party imports. Math is Gauss-Newton with LM damping; the 3-parameter
model y = exp(-b1*x)/(b2+b3*x) has an analytic Jacobian:
    f      = exp(-b1*x) / (b2 + b3*x)
    df/db1 = -x*f
    df/db2 = -exp(-b1*x)/(b2+b3*x)^2
    df/db3 = -x*exp(-b1*x)/(b2+b3*x)^2
"""
import math

from chwirut_data import load, split, data_sha256


def model(b, x):
    b1, b2, b3 = b
    den = b2 + b3 * x
    return math.exp(-b1 * x) / den if den != 0 else float("inf")


def jacobian(b, x):
    b1, b2, b3 = b
    e = math.exp(-b1 * x)
    den = b2 + b3 * x
    if den == 0:
        return [0.0, 0.0, 0.0]
    f = e / den
    return [-x * f, -e / (den * den), -x * e / (den * den)]


def solve_linear(A, v):
    """Gaussian elimination with partial pivoting on an n x n symmetric A."""
    n = len(A)
    M = [row[:] + [v[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-30:
            return None
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        for r in range(c + 1, n):
            fac = M[r][c] / pv
            for k in range(c, n + 1):
                M[r][k] -= fac * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n]
        for k in range(r + 1, n):
            s -= M[r][k] * x[k]
        x[r] = s / M[r][r]
    return x


def rss(b, pts):
    return sum((model(b, x) - y) ** 2 for x, y in pts)


def levenberg_marquardt(start, pts, iters=400):
    b = list(start)
    n = 3
    lam = 1e-3
    prev = rss(b, pts)
    for _ in range(iters):
        # normal equations J^T J and J^T r
        JtJ = [[0.0] * n for _ in range(n)]
        Jtr = [0.0] * n
        for x, y in pts:
            g = jacobian(b, x)
            r = model(b, x) - y
            for i in range(n):
                Jtr[i] += g[i] * r
                for j in range(n):
                    JtJ[i][j] += g[i] * g[j]
        improved = False
        for _try in range(40):
            A = [[JtJ[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
            step = solve_linear(A, [-v for v in Jtr])
            if step is None:
                lam *= 10
                continue
            cand = [b[i] + step[i] for i in range(n)]
            if cand[0] <= 0 or cand[1] <= 0 or cand[2] <= 0:
                lam *= 10
                continue
            cr = rss(cand, pts)
            if math.isfinite(cr) and cr < prev:
                b = cand
                prev = cr
                lam = max(lam * 0.5, 1e-9)
                improved = True
                break
            lam *= 10
        if not improved:
            break
    return b, prev


def rmse(b, pts):
    return math.sqrt(rss(b, pts) / len(pts))


def linear_baseline(train, xs):
    # OLS y = a0 + a1*x fitted ONLY on train
    n = len(train)
    sx = sum(x for x, _ in train); sy = sum(y for _, y in train)
    sxx = sum(x * x for x, _ in train); sxy = sum(x * y for x, y in train)
    a1 = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a0 = (sy - a1 * sx) / n
    return rmse_generic(lambda x: a0 + a1 * x, xs)


def mean_baseline(train, xs):
    m = sum(y for _, y in train) / len(train)
    return rmse_generic(lambda x: m, xs)


def rmse_generic(fn, pts):
    return math.sqrt(sum((fn(x) - y) ** 2 for x, y in pts) / len(pts))


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def run():
    rows = load("Chwirut2.dat")
    train, hold = split(rows, 5.0)
    out = {}
    out["n_obs"] = len(rows)
    out["n_train"] = len(train)
    out["n_holdout"] = len(hold)
    out["data_sha256_canonical"] = data_sha256(rows)

    starts = [[0.1, 0.01, 0.02], [0.15, 0.008, 0.01]]

    # ---- known-answer cross-check: fit on ALL 54, compare to NIST certified
    certified = {"b1": 0.16657666537, "b2": 0.0051653291286, "b3": 0.012150007096}
    best_full = None
    for st in starts:
        b, r = levenberg_marquardt(st, rows)
        if best_full is None or r < best_full[1]:
            best_full = (b, r)
    bfull, rf = best_full
    relerr = {k: rel(bfull[i], certified[k]) for i, k in enumerate(["b1", "b2", "b3"])}
    out["known_answer"] = {
        "fitted": dict(zip(["b1", "b2", "b3"], bfull)),
        "certified": certified,
        "rel_error": relerr,
        "max_rel_error": max(relerr.values()),
        "within_1e-4": max(relerr.values()) < 1e-4,
    }

    # ---- pre-registered split: fit on train only, predict holdout
    fits = []
    for st in starts:
        b, r = levenberg_marquardt(st, train)
        fits.append((b, r, st))
    fits.sort(key=lambda t: t[1])
    btr, rss_tr, chosen_start = fits[0]
    train_rmse = math.sqrt(rss_tr / len(train))
    hold_rmse = rmse(btr, hold)
    hold_mae = sum(abs(model(btr, x) - y) for x, y in hold) / len(hold)
    hold_max = max(abs(model(btr, x) - y) for x, y in hold)
    lin = linear_baseline(train, hold)
    mn = mean_baseline(train, hold)
    ratio = hold_rmse / train_rmse
    gate = (hold_rmse < 3 * train_rmse) and (hold_rmse < lin)
    out["holdout"] = {
        "chosen_start": chosen_start,
        "fitted_params": dict(zip(["b1", "b2", "b3"], btr)),
        "train_rmse": train_rmse,
        "holdout_rmse": hold_rmse,
        "holdout_mae": hold_mae,
        "holdout_max_abs": hold_max,
        "ratio_holdout_over_train": ratio,
        "baseline_linear_holdout_rmse": lin,
        "baseline_mean_holdout_rmse": mn,
        "decision_gate_limited_support": bool(gate),
        "per_point": [
            {"x": x, "y": y, "pred": model(btr, x), "abs_err": abs(model(btr, x) - y)}
            for x, y in hold
        ],
    }

    # ---- negative control: cripple the training set (3 points). The SAME
    # pre-registered gate must catch this -> gate FAILS. This is the R6
    # self-falsification: the harness must be able to reject a bad fit.
    tiny = train[:3]
    b_bad, rss_bad = levenberg_marquardt([0.1, 0.01, 0.02], tiny)
    train_rmse_bad = math.sqrt(rss_bad / len(tiny))
    hold_rmse_bad = rmse(b_bad, hold)
    lin_bad = linear_baseline(tiny, hold)
    gate_bad = (hold_rmse_bad < 3 * train_rmse_bad) and (hold_rmse_bad < lin_bad)
    out["negative_control"] = {
        "note": "fit on 3 points only; the pre-registered gate must REJECT this",
        "params": dict(zip(["b1", "b2", "b3"], b_bad)),
        "train_rmse_on_3pt": train_rmse_bad,
        "holdout_rmse_on_3pt_fit": hold_rmse_bad,
        "holdout_rmse_full_fit": hold_rmse,
        "degrades_vs_full_fit": bool(hold_rmse_bad > hold_rmse),
        "gate_rejects_crippled_fit": (not gate_bad),
    }
    return out


if __name__ == "__main__":
    import json, sys
    o = run()
    print(json.dumps(o, indent=2, ensure_ascii=False))
    ka = o["known_answer"]
    ok_ka = ka["max_rel_error"] < 1e-4
    print("\n[known-answer reproduces NIST certified <1e-4]:", ok_ka, file=sys.stderr)
    print("[gate limited_support]:", o["holdout"]["decision_gate_limited_support"], file=sys.stderr)
    print("[negative control degrades]:", o["negative_control"]["degrades_vs_full_fit"], file=sys.stderr)
