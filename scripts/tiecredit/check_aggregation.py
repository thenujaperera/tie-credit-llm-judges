"""Leaderboard-level identity check. Run: python -I check_aggregation.py tiecredit_methods.csv rescore_all.csv [out.json]

Per method, on the same documents (groups where the human scores are constant dropped, groups where the
method is constant counted as tau-b = 0), tau_b_zero = tau_rand + tc by definition, and every group has the same
weight. For each of the compared pairs (ranker A minus ranker B) this script checks
  1. delta tau_b = delta tau_rand + delta tc          (exact, tolerance 1e-9)
  2. how often sign(delta tau_rand) differs from sign(delta d), d = unweighted mean of Somers' D
     (random tie-breaking scores the mean of d*sqrt(B/n0), not the mean of d)
  3. how often delta tau_b > 0 but delta tc > delta tau_b, so a random-break comparison reverses the verdict."""
import sys, json
import numpy as np, pandas as pd

m = pd.read_csv(sys.argv[1]); r = pd.read_csv(sys.argv[2]); key = ["study", "aspect", "level"]
a = r[key + ["A", "B"]].merge(m, left_on=key + ["A"], right_on=key + ["method"]).rename(
    columns={"tau_same_docs": "ta", "tau_rand": "ra", "tc": "ca", "d": "da"})[key + ["A", "B", "ta", "ra", "ca", "da"]]
b = m.rename(columns={"tau_same_docs": "tb", "tau_rand": "rb", "tc": "cb", "d": "db"})[key + ["method", "tb", "rb", "cb", "db"]]
x = a.merge(b, left_on=key + ["B"], right_on=key + ["method"])
x["dtau"], x["drand"], x["dtc"], x["dd"] = x.ta - x.tb, x.ra - x.rb, x.ca - x.cb, x.da - x.db
err = float(np.abs(x.dtau - x.drand - x.dtc).max())
assert len(x) == len(r) and err < 1e-9, (len(x), len(r), err)
nz = (x.dtau.abs() > 1e-12) & (x.drand.abs() > 1e-12) & (x.dd.abs() > 1e-12)
out = dict(comparisons=int(len(x)), max_abs_identity_error=err,
           sign_drand_differs_from_dd=int((np.sign(x.drand) != np.sign(x.dd))[nz].sum()),
           sign_dtau_differs_from_drand=int((np.sign(x.dtau) != np.sign(x.drand))[nz].sum()),
           sign_dtau_differs_from_dd=int((np.sign(x.dtau) != np.sign(x.dd))[nz].sum()),
           reversal_dtau_pos_dtc_gt_dtau=int(((x.dtau > 0) & (x.dtc > x.dtau)).sum()),
           dtau_pos=int((x.dtau > 0).sum()), compared_nonzero=int(nz.sum()),
           # Shen et al. is scored once over the pooled items (level "dataset"); the identity is checked there too
           pooled_comparisons=int((x.level == "dataset").sum()),
           pooled_max_abs_identity_error=float(np.abs(x.dtau - x.drand - x.dtc)[x.level == "dataset"].max()))
print(json.dumps(out, indent=1))
if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"), indent=1)
