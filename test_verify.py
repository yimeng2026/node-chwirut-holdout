"""Hard assertions for the Chwirut2 independent reproduction (R6/R7).

Run: python test_verify.py   -> prints ALL_PASS and exits nonzero on any fail.
The node is only credible because these checks are NEGATIVE-capable: the same
harness must reject a crippled fit, not only bless the good one.
"""
import math
import verify_chwirut as V

o = V.run()
fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


# data provenance sanity
check("n_obs=54", o["n_obs"] == 54)
check("train=47 holdout=7", o["n_train"] == 47 and o["n_holdout"] == 7)

# (1) known-answer: independent solver reproduces NIST certified params < 1e-4
check("known_answer_within_1e-4", o["known_answer"]["within_1e-4"])
check("known_answer_tight_1e-6", o["known_answer"]["max_rel_error"] < 1e-6)

# (2) pre-registered holdout gate passes on the honest full-train fit
h = o["holdout"]
check("gate_limited_support_true", h["decision_gate_limited_support"] is True)
check("holdout_better_than_linear_baseline",
      h["holdout_rmse"] < h["baseline_linear_holdout_rmse"])
check("holdout_ratio_lt_3", h["ratio_holdout_over_train"] < 3.0)

# (3) NEGATIVE control: cripple train set -> degrades AND gate rejects
nc = o["negative_control"]
check("neg_control_degrades", nc["degrades_vs_full_fit"] is True)
check("neg_control_gate_rejects", nc["gate_rejects_crippled_fit"] is True)

# (4) determinism: re-running gives identical params
o2 = V.run()
d = max(abs(o["known_answer"]["fitted"][k] - o2["known_answer"]["fitted"][k])
        for k in ["b1", "b2", "b3"])
check("deterministic", d < 1e-12)

print("\nALL_PASS=", len(fails) == 0, "| fails=", fails)
raise SystemExit(0 if not fails else 1)
