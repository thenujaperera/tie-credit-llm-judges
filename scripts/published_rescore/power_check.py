"""Topical-Chat power check (review of v31, point 10). Run: python -I power_check.py rescore_all.csv [out.csv]
For the Topical-Chat comparisons with a significant tau-b difference that Somers' D does not confirm, compares the
interval widths and point estimates of the two differences, and their tie gaps, with the other studies."""
import sys
import numpy as np, pandas as pd
r = pd.read_csv(sys.argv[1])
r["w_tau"], r["w_d"] = r.dtau_hi - r.dtau_lo, r.dD_hi - r.dD_lo
r["z_tau"], r["z_d"] = r.dtau / (r.w_tau / 3.92), r.dD / (r.w_d / 3.92)
print("Median 95% interval width of the difference, by study (tau-b / Somers' D / ratio):")
for st, g in r.groupby("study"):
    print(f"  {st:28s} n={len(g):3d}  {g.w_tau.median():.3f} / {g.w_d.median():.3f} / {(g.w_d / g.w_tau).median():.2f}   median |z| {g.z_tau.abs().median():.2f} / {g.z_d.abs().median():.2f}")
tc = r[r.study == "Chiang & Lee Topical-Chat"]; u = tc[tc.tau_sig & ~tc.D_sig].copy()
print(f"Topical-Chat: {len(u)} significant tau-b differences not significant on Somers' D")
print(f"  same sign: {(np.sign(u.dtau) == np.sign(u.dD)).sum()} of {len(u)}; median dD/dtau {(u.dD / u.dtau).median():.2f}; "
      f"median width ratio d/tau {(u.w_d / u.w_tau).median():.2f}; aspects {u.aspect.value_counts().to_dict()}; |tie gap| {u.dties.abs().min():.2f} to {u.dties.abs().max():.2f}")
print(u[["aspect", "A", "B", "dtau", "dtau_lo", "dtau_hi", "dD", "dD_lo", "dD_hi", "dties"]].round(3).to_string(index=False))
if len(sys.argv) > 2: u.to_csv(sys.argv[2], index=False)
