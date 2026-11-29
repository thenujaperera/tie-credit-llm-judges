"""Checks for tiecredit.py. Run: python test_tiecredit.py [wang_summeval.json tiecredit_methods.csv]"""
import os, sys, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works with python -I too
import numpy as np
from scipy.stats import kendalltau
from tiecredit import pair_stats, tie_report, compare

rng = np.random.default_rng(1)

# 1. identity tau_b = d * sqrt(B/A) and d = (P - Q) / B, against a brute-force pair count
for _ in range(200):
    n = rng.integers(3, 15); h = rng.integers(1, 6, n).astype(float); p = rng.integers(1, 4, n).astype(float)
    s = pair_stats(p, h)
    if s["B"] == 0 or s["A"] == 0: continue
    N = sum(np.sign(p[i] - p[j]) * np.sign(h[i] - h[j]) for i, j in itertools.combinations(range(n), 2))
    assert abs(s["d"] - N / s["B"]) < 1e-9
    assert abs(s["tau_b"] - kendalltau(p, h).statistic) < 1e-12
    assert abs(s["tau_b"] - s["d"] * np.sqrt(s["B"] / s["A"])) < 1e-9
print("identity: ok")

# 2. tau_rand = d * sqrt(B/n0) is the expected tau-b when ties are broken at random (Monte Carlo)
h = rng.integers(1, 6, 12).astype(float); p = rng.integers(1, 4, 12).astype(float)
r = tie_report(p, h, boot=0)
sim = np.mean([kendalltau(p + rng.uniform(0, 1e-6, 12), h).statistic for _ in range(20000)])
assert abs(sim - r["tau_rand"]) < 0.005, (sim, r["tau_rand"])
print(f"random tie-break: simulated {sim:.4f}, formula {r['tau_rand']:.4f}: ok")

# 3. an untied ranker has zero tie credit; rounding a ranker raises tc
x = rng.normal(size=300); g = np.repeat(np.arange(30), 10); hh = np.round(x + rng.normal(size=300))
assert abs(tie_report(x, hh, g, boot=0)["tc"]) < 1e-12
assert tie_report(np.round(x), hh, g, boot=0)["tc"] > 0.02
c = compare(np.round(x), x, hh, g, boot=200)
assert c["more_tied"] == 1 and c["d_d"] < 0
print("untied / rounded:", c["verdict"], "| d ratio %.3f vs cutoff %.3f: ok" % (c["d_ratio"], c["cutoff"]))

# 3b. edge cases and leaderboard-level aggregation (Malinda items: constant ranker, human ties, negative association, weights)
# (i) constant ranker: A = 0, tau-b undefined, d = 0, zero-extended tau-b = 0
st = pair_stats(np.ones(6), np.arange(6.0)); assert st["A"] == 0 and np.isnan(st["tau_b"]) and st["d"] == 0.0
# (ii) constant human scores: B = 0, group has no tau-b and is dropped from every average
assert pair_stats(np.arange(6.0), np.ones(6))["B"] == 0
hc = np.concatenate([np.ones(6), np.arange(6.0)]); pc = np.concatenate([np.arange(6.0), np.arange(6.0)]); gc = np.repeat([0, 1], 6)
assert tie_report(pc, hc, gc, boot=0)["groups"] == 1
# (iii) a ranker constant in one group: published tau-b skips that group, zero-extended tau-b counts it as 0
pc2 = np.concatenate([np.arange(6.0), np.ones(6)]); hh2 = np.concatenate([np.arange(6.0), np.arange(6.0)])
rr = tie_report(pc2, hh2, gc, boot=0)
assert abs(rr["tau_b"] - 1.0) < 1e-12 and abs(rr["tau_b_same_groups"] - 0.5) < 1e-12 and abs(rr["d"] - 0.5) < 1e-12
# (iv) negative association: d < 0 and tie credit is negative, TC = tau_b * (1 - sqrt(A/n0))
hn = rng.integers(1, 6, 40).astype(float); pn = np.round(-hn + rng.normal(0, .5, 40)); rn = tie_report(pn, hn, boot=0)
sn = pair_stats(pn, hn)
assert rn["d"] < 0 and rn["tc"] < 0 and abs(rn["tc"] - sn["tau_b"] * (1 - np.sqrt(sn["A"] / sn["n0"]))) < 1e-12
# (v) unequal group weights: random tie-breaking scores the mean of d*sqrt(B/n0), not the mean of d.
#     Two judges, two groups (group 0 has many human ties); the mean of d prefers X, random tie-breaking prefers Y.
hx = [1,1,2,1,1,1,1,2,7,1,3,8,5,2,4,6]
px = [1,4,3,3,2,2,4,5,5,4,2,1,3,3,3,3]; py = [1,2,1,5,5,5,3,5,5,2,1,5,3,3,5,5]; gx = np.repeat([0, 1], 8)
X, Y = tie_report(px, hx, gx, boot=0), tie_report(py, hx, gx, boot=0)
assert X["d"] - Y["d"] > 0.03 and X["tau_rand"] - Y["tau_rand"] < -0.03
assert abs((X["tau_b_same_groups"] - Y["tau_b_same_groups"]) - ((X["tau_rand"] - Y["tau_rand"]) + (X["tc"] - Y["tc"]))) < 1e-12
mc = np.mean([np.mean([kendalltau(np.asarray(px, float)[gx == k] + rng.uniform(0, 1e-6, 8), np.asarray(hx, float)[gx == k]).statistic
                       for k in (0, 1)]) for _ in range(20000)])
assert abs(mc - X["tau_rand"]) < 0.005, (mc, X["tau_rand"])
print("edge cases, tie-credit sign, unequal group weights and the aggregation counterexample: ok")

# 4. optional: reproduce the published re-score (Wang et al., SummEval) from tiecredit_all.py output
if len(sys.argv) == 3:
    import pandas as pd
    W = json.load(open(sys.argv[1])); ref = pd.read_csv(sys.argv[2])
    for asp in ["coherence", "consistency", "fluency", "relevance"]:
        for key, name in (("chatgpt_" + asp, "ChatGPT stars"), ("bart_score_cnn_src_hypo", "bart_score_cnn_src_hypo")):
            pr, hu, gr = [], [], []
            for doc in W:
                for s in W[doc]["sys_summs"].values():
                    pr.append(s["scores"][key]); hu.append(s["scores"][asp]); gr.append(doc)
            r = tie_report(pr, hu, gr, boot=0)
            row = ref[(ref.study == "Wang et al.") & (ref.aspect == asp) & (ref.method == name)].iloc[0]
            for a, b in (("tau_b", "tau"), ("d", "d"), ("tc", "tc"), ("ties", "ties")):
                assert abs(r[a] - row[b]) < 1e-9, (asp, name, a, r[a], row[b])
    print("Wang et al. re-score reproduced exactly: ok")
