"""Paper table for the held-out judge selection on all 20 leaderboards (Section V-M).
Usage: python make_table_selection.py <selection_dir> <tables.json>   (adds TABLE_ALLBOARDS to tables.json)"""
import json, sys
import pandas as pd
d, out = sys.argv[1:3]
A = pd.read_csv(f"{d}/selection_per_leaderboard.csv")
NAME = dict(tau_b_published="τ-b as each study computed it", tau_b0="τ-b, zero-extended average", d="Somers' d",
            tau_rand="τ-b with ties broken at random", spearman="Spearman's ρ", acc_star="acc\\* (ε tuned on the training half)",
            direct_utility="Best-of-n result on the training half", random="A method chosen at random")
ch, un = A[A.leader_changes], A[~A.leader_changes]
base = A.ng_tau_b_published.mean()
rows = ["| Rule used to choose the judge | All 20 | Leader changes (9) | Leader same (11) | Minus τ-b, all 20 |", "|---|---|---|---|---|"]
for r in NAME:
    c = "ng_" + r
    rows.append(f"| {NAME[r]} | {A[c].mean():.3f} | {ch[c].mean():.3f} | {un[c].mean():.3f} | {'0' if r == 'tau_b_published' else f'{A[c].mean() - base:+.3f}'.replace('-', '−')} |")
T = json.load(open(out)); T["TABLE_ALLBOARDS"] = "\n".join(rows)
json.dump(T, open(out, "w"), ensure_ascii=False, indent=1)
print(T["TABLE_ALLBOARDS"])
