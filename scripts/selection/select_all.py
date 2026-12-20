"""Held-out judge selection on all 20 leaderboards (frozen plan: scripts/selection/PROTOCOL.md). No API calls.
Loads the released outputs exactly as scripts/downstream/downstream.py does (its loading code is executed, nothing else).
Usage: python select_all.py <geval_dir> <wang_summeval.json> <shen_dir> <chiang_dir> <current_scores.csv> <leaderboards.csv> <out_dir> [n_boot]"""
import sys, os, json
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from scipy.stats import kendalltau, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
geval_dir, wang_fp, shen_dir, chiang_dir, cur_fp, lb_fp, out_dir = sys.argv[1:8]
NBOOT = int(sys.argv[8]) if len(sys.argv) > 8 else 1000
os.makedirs(out_dir, exist_ok=True)
LOG = open(os.path.join(out_dir, "select_all.log"), "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

# ---- load the released outputs with downstream.py's own code (up to its per-document section)
src = open(os.path.join(HERE, "..", "downstream", "downstream.py")).read().split("# ---------------- per-document best-of-n values")[0]
sys.argv = ["downstream.py", geval_dir, wang_fp, shen_dir, chiang_dir, "-", cur_fp, out_dir]
ns = {"__name__": "loader"}; exec(src, ns); M = ns["M"]

# SummEval document ids are shared by G-Eval, Wang et al., Shen et al. and the 2026 run; downstream.py keys Chiang &
# Lee's SummEval outputs by source text, so map it to the doc_id stored in Chiang & Lee's own files.
src2doc = {}
import glob
for fp in glob.glob(f"{chiang_dir}/summeval/*.json"):
    for x in json.load(open(fp)): src2doc[x["source"]] = x["doc_id"]
def cluster_id(study, doc):
    if study == "Chiang & Lee Topical-Chat": return ("TC", doc)
    if study == "Chiang & Lee SummEval": return ("SE", src2doc[doc])
    return ("SE", doc)

LB = pd.read_csv(lb_fp)
LB["leaderboard"] = LB.study + " | " + LB.aspect
POOLED = {"Shen et al."}

# ---- per-group statistics for every method (computed once)
def group_stats(p, h, eps):
    p = np.round(np.asarray(p, float), 9); h = np.asarray(h, float)
    ok = ~np.isnan(p); pp = np.where(ok, p, -np.inf)
    top = pp == pp.max(); best = h.max(); avg = h.mean()
    pick = h[top].mean(); hit = np.mean(h[top] == best)
    q, hh = p[ok], h[ok]; n = len(q); n0 = n * (n - 1) / 2
    i, j = np.triu_indices(n, 1); dp = np.sign(q[i] - q[j]); dh = np.sign(hh[i] - hh[j])
    A = (dp != 0).sum(); Bh = (dh != 0).sum(); S = (dp * dh).sum()
    tb = S / np.sqrt(A * Bh) if A > 0 and Bh > 0 else np.nan
    d = S / Bh if Bh > 0 else np.nan
    tr = d * np.sqrt(Bh / n0) if A > 0 and Bh > 0 else 0.0
    rho = spearmanr(q, hh).statistic if A > 0 and Bh > 0 else 0.0
    ad = np.abs(q[i] - q[j]); tieh = dh == 0
    acc = np.array([((ad <= e) & tieh).sum() + ((ad > e) & (np.sign(q[i] - q[j]) == dh) & ~tieh).sum() for e in eps]) / max(len(i), 1)
    return dict(tb=tb, tb0=0.0 if np.isnan(tb) else tb, d=d, tr=tr, rho=0.0 if np.isnan(rho) else rho, acc=acc,
                pick=pick, best=best, avg=avg, hit=hit, ng=(pick - avg) / (best - avg), regret=best - pick)

def eps_grid(groups_pred):
    allad = np.concatenate([np.abs(np.subtract.outer(p, p))[np.triu_indices(len(p), 1)] for p in groups_pred])
    allad = allad[~np.isnan(allad)]; nz = allad[allad > 0]
    return np.unique(np.concatenate([[0.0], np.quantile(nz, np.linspace(0, 1, 41)) if len(nz) else []]))

def build(study, aspect, methods, drop_system=None):
    methods = sorted(methods)
    keys = sorted(set.intersection(*[set(M[(study, aspect, m)]) for m in methods]), key=str)
    # Chiang & Lee's released files miss a few outputs, and not the same ones for every prompt variant. So every
    # method is scored on the outputs that ALL methods of the leaderboard rated (matched by system id), in a fixed
    # order; otherwise methods would pick from different candidate sets and the result would depend on set order.
    common = {}
    for k in keys:
        ids = [[str(s) for s in M[(study, aspect, m)][k][0]] for m in methods]
        c = set.intersection(*[set(x) for x in ids]) - {drop_system}
        common[k] = sorted(c) if all(len(x) == len(set(x)) for x in ids) else None
    def arrays(m, k):
        sid, p, h = M[(study, aspect, m)][k]
        pos = {str(s): i for i, s in enumerate(sid)}; idx = [pos[s] for s in common[k]]
        return np.asarray(p, float)[idx], np.asarray(h, float)[idx]
    keys = [k for k in keys if common[k] is not None and len(common[k]) >= 2 and np.ptp(arrays(methods[0], k)[1]) > 0]
    G = {"keys": keys, "cl": [cluster_id(study, k) for k in keys], "methods": sorted(methods), "stats": {}, "raw": {}}
    for m in G["methods"]:
        eps = eps_grid([arrays(m, k)[0] for k in keys])
        st = [group_stats(*arrays(m, k), eps) for k in keys]
        G["stats"][m] = {c: np.array([s[c] for s in st]) for c in ("tb", "tb0", "d", "tr", "rho", "pick", "best", "avg", "hit", "ng", "regret")}
        G["stats"][m]["acc"] = np.vstack([s["acc"] for s in st])
        if study in POOLED: G["raw"][m] = [arrays(m, k) for k in keys]
    return G

RULES = ["tau_b_published", "tau_b0", "d", "tau_rand", "spearman", "acc_star", "direct_utility"]
def wmean(x, w): return np.nansum(x * w) / np.sum(w * ~np.isnan(x)) if np.any(w * ~np.isnan(x)) else np.nan

def rule_value(G, m, rule, w, study, pooled=True):
    s = G["stats"][m]
    if rule == "tau_b_published":
        if study in POOLED and pooled:
            idx = np.where(w > 0)[0]
            P = np.concatenate([np.repeat(G["raw"][m][i][0][None], int(w[i]), 0).ravel() for i in idx])
            H = np.concatenate([np.repeat(G["raw"][m][i][1][None], int(w[i]), 0).ravel() for i in idx])
            ok = ~np.isnan(P); return kendalltau(np.round(P[ok], 9), H[ok]).statistic
        return wmean(s["tb"], w)
    if rule == "tau_b0": return wmean(s["tb0"], w)
    if rule == "d": return wmean(s["d"], w)
    if rule == "tau_rand": return wmean(s["tr"], w)
    if rule == "spearman": return wmean(s["rho"], w)
    if rule == "acc_star": return np.max((s["acc"] * w[:, None]).sum(0) / w.sum())
    if rule == "direct_utility": return wmean(s["pick"], w)

def leader(G, rule, w, study, pooled=True):
    vals = [(np.round(rule_value(G, m, rule, w, study, pooled), 12), m) for m in G["methods"]]
    best = max(v for v, _ in vals if not np.isnan(v)); return [m for v, m in vals if v == best][0]

def outcome(G, m, w, key="ng"): return wmean(G["stats"][m][key], w)

# ---- build all leaderboards
boards = {}
for r in LB.itertuples():
    methods = list(set(m for (s, a, m) in M if s == r.study and a == r.aspect))
    boards[r.leaderboard] = (r.study, build(r.study, r.aspect, methods), bool(r.top_changes))
cur = {}
for asp in ("relevance", "consistency"):
    if ("2026 Gemini Decision 1", asp, "integer") in M:
        cur["2026 Gemini Decision 1 | " + asp] = ("2026 Gemini Decision 1", build("2026 Gemini Decision 1", asp, ["integer", "weighted"]), None)
for name, (st, G, ch) in {**boards, **cur}.items():
    log(f"{name}: {len(G['keys'])} groups, {len(G['methods'])} methods")
# check: full-data leaders under published tau-b and d match leaderboards.csv
for r in LB.itertuples():
    st, G, _ = boards[r.leaderboard]; w = np.ones(len(G["keys"]))
    lt, ld = leader(G, "tau_b_published", w, st), leader(G, "d", w, st)
    log(f"  full-data leaders {r.leaderboard}: tau-b {lt} (csv {r.top_tau}) | d {ld} (csv {r.top_d})")

# ---- splits shared across studies: SummEval doc ids, Topical-Chat contexts
all_cl = sorted({c for _, G, _ in list(boards.values()) + list(cur.values()) for c in G["cl"]}, key=str)
SE = [c for c in all_cl if c[0] == "SE"]; TC = [c for c in all_cl if c[0] == "TC"]

def split_masks(G, train_set):
    tr = np.array([c in train_set for c in G["cl"]], float); return tr, 1.0 - tr

def run_splits(bset, n_split, rng, weights=None, rules=RULES, shen_pooled=True):
    """Returns dict leaderboard -> {rule: array of held-out ng per split}, plus random-method ng."""
    out = {b: defaultdict(list) for b in bset}
    se_ids = SE if weights is None else [c for c in SE if weights.get(c, 0) > 0]
    tc_ids = TC if weights is None else [c for c in TC if weights.get(c, 0) > 0]
    for _ in range(n_split):
        pse = rng.permutation(len(se_ids)); ptc = rng.permutation(len(tc_ids))
        train = {se_ids[i] for i in pse[: len(se_ids) // 2]} | {tc_ids[i] for i in ptc[: len(tc_ids) // 2]}
        for b in bset:
            st, G, _ = bset[b]
            cnt = np.ones(len(G["keys"])) if weights is None else np.array([weights.get(c, 0) for c in G["cl"]], float)
            tr, te = split_masks(G, train); wtr, wte = tr * cnt, te * cnt
            if wtr.sum() == 0 or wte.sum() == 0: continue
            for rule in rules:
                m = leader(G, rule, wtr, st, shen_pooled); out[b][rule].append(outcome(G, m, wte))
                out[b][rule + "__leader"].append(m)
            out[b]["random"].append(np.mean([outcome(G, m, wte) for m in G["methods"]]))
            for key in ("pick", "hit", "regret"):
                for rule in ("tau_b_published", "d"):
                    m = out[b][rule + "__leader"][-1]; out[b][f"{rule}__{key}"].append(outcome(G, m, wte, key))
    return out

# ---- (1) main: 500 splits, all rules
rng = np.random.default_rng(0)
main = run_splits(boards, 500, rng)
rows = []
for b, (st, G, ch) in boards.items():
    o = main[b]; row = dict(leaderboard=b, study=st, leader_changes=ch, groups=len(G["keys"]), methods=len(G["methods"]))
    for rule in RULES + ["random"]: row[f"ng_{rule}"] = np.mean(o[rule])
    for rule in ("tau_b_published", "d"):
        for key in ("pick", "hit", "regret"): row[f"{key}_{rule}"] = np.mean(o[f"{rule}__{key}"])
    diff = np.array(o["d"]) - np.array(o["tau_b_published"])
    row.update(diff_d_minus_tau=diff.mean(), share_d_better=np.mean(diff > 1e-12), share_tau_better=np.mean(diff < -1e-12),
               share_same=np.mean(np.abs(diff) <= 1e-12),
               tau_leaders=dict(Counter(o["tau_b_published__leader"]).most_common(3)), d_leaders=dict(Counter(o["d__leader"]).most_common(3)))
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv(os.path.join(out_dir, "selection_per_leaderboard.csv"), index=False)
primary = R.diff_d_minus_tau.mean()
summ = {"primary_mean_ng_diff_d_minus_tau_b_published_20_leaderboards": primary,
        "rule_mean_ng": {rule: R[f"ng_{rule}"].mean() for rule in RULES + ["random"]},
        "rule_minus_tau_b_published": {rule: (R[f"ng_{rule}"] - R.ng_tau_b_published).mean() for rule in RULES + ["random"]},
        "d_minus_direct_utility": (R.ng_d - R.ng_direct_utility).mean(),
        "changed_9_mean_diff": R[R.leader_changes].diff_d_minus_tau.mean(), "unchanged_11_mean_diff": R[~R.leader_changes].diff_d_minus_tau.mean(),
        "boards_d_better_on_average": int((R.diff_d_minus_tau > 1e-12).sum()), "boards_tau_better_on_average": int((R.diff_d_minus_tau < -1e-12).sum())}
log("=== main (500 splits)"); log(R[["leaderboard", "ng_tau_b_published", "ng_d", "ng_direct_utility", "ng_random", "diff_d_minus_tau", "share_d_better", "share_tau_better", "share_same"]].round(3).to_string())
log(json.dumps(summ, indent=1, default=float))

# ---- (2) Shen within-document panel: rule 1 for Shen uses the macro tau-b
rngB = np.random.default_rng(0)
shen_b = {b: v for b, v in boards.items() if v[0] == "Shen et al."}
sw = run_splits(shen_b, 500, rngB, rules=["tau_b_published", "d"], shen_pooled=False)
shen_rows = [dict(leaderboard=b, ng_tau_b_within=np.mean(sw[b]["tau_b_published"]), ng_d=np.mean(sw[b]["d"]),
                  diff=np.mean(np.array(sw[b]["d"]) - np.array(sw[b]["tau_b_published"])),
                  tau_leaders=dict(Counter(sw[b]["tau_b_published__leader"]).most_common(2))) for b in shen_b]
pd.DataFrame(shen_rows).to_csv(os.path.join(out_dir, "selection_shen_within_doc.csv"), index=False)
R2 = R.set_index("leaderboard").copy()
for r in shen_rows: R2.loc[r["leaderboard"], "diff_d_minus_tau"] = r["diff"]
summ["primary_with_shen_within_doc"] = R2.diff_d_minus_tau.mean()
log("=== Shen within-document"); log(pd.DataFrame(shen_rows).round(3).to_string())

# ---- (3) 2026 panel
rngC = np.random.default_rng(0)
cp = run_splits(cur, 500, rngC, rules=["tau_b_published", "d"])
cur_rows = [dict(leaderboard=b, ng_tau=np.mean(cp[b]["tau_b_published"]), ng_d=np.mean(cp[b]["d"]),
                 diff=np.mean(np.array(cp[b]["d"]) - np.array(cp[b]["tau_b_published"])),
                 tau_leaders=dict(Counter(cp[b]["tau_b_published__leader"])), d_leaders=dict(Counter(cp[b]["d__leader"]))) for b in cur]
pd.DataFrame(cur_rows).to_csv(os.path.join(out_dir, "selection_2026_panel.csv"), index=False)
log("=== 2026 panel"); log(pd.DataFrame(cur_rows).round(3).to_string())

# ---- (4) cluster bootstrap of the whole cross-fit (1,000 resamples x 20 splits, seed 1)
rngD = np.random.default_rng(1); boot, boot_b = [], defaultdict(list)
for bi in range(NBOOT):
    wts = Counter([SE[i] for i in rngD.integers(0, len(SE), len(SE))]) + Counter([TC[i] for i in rngD.integers(0, len(TC), len(TC))])
    o = run_splits(boards, 20, rngD, weights=wts, rules=["tau_b_published", "d"])
    diffs = []
    for b in boards:
        if not o[b]["d"]: continue
        x = np.mean(np.array(o[b]["d"]) - np.array(o[b]["tau_b_published"])); diffs.append(x); boot_b[b].append(x)
    boot.append(np.mean(diffs))
    if (bi + 1) % 100 == 0: log(f"  bootstrap {bi + 1}/{NBOOT}")
boot = np.array(boot)
summ["primary_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
summ["primary_boot_share_le0"] = float(np.mean(boot <= 0))
pv = []
for b in boards:
    x = np.array(boot_b[b]); p = min(1.0, 2 * min(np.mean(x <= 0), np.mean(x >= 0))) if len(x) else np.nan
    pv.append((b, float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), p))
P = pd.DataFrame(pv, columns=["leaderboard", "ci_lo", "ci_hi", "p_boot"]).sort_values("p_boot").reset_index(drop=True)
k = len(P); holm = np.maximum.accumulate([(k - i) * p for i, p in enumerate(P.p_boot)]); P["p_holm"] = np.minimum(1, holm)
P.to_csv(os.path.join(out_dir, "selection_per_leaderboard_boot.csv"), index=False)
log("=== cluster bootstrap"); log(P.round(4).to_string()); log("primary CI", summ["primary_ci95"])

# ---- (5) leave-one-system-out on the primary (SummEval systems; 500 splits, seed 0)
SE_STUDIES = ("G-Eval (proxy)", "Wang et al.", "Shen et al.", "Chiang & Lee SummEval")
systems = sorted({str(s) for (st, a, m), D in M.items() if st in SE_STUDIES for k in D for s in D[k][0]})
loso = []
for sy in systems:
    bb = {}
    for r in LB.itertuples():
        methods = list(set(m for (s, a, m) in M if s == r.study and a == r.aspect))
        ds = sy if r.study in SE_STUDIES else None
        bb[r.leaderboard] = (r.study, build(r.study, r.aspect, methods, drop_system=ds), bool(r.top_changes))
    o = run_splits(bb, 500, np.random.default_rng(0), rules=["tau_b_published", "d"])
    loso.append(dict(dropped=sy, primary=np.mean([np.mean(np.array(o[b]["d"]) - np.array(o[b]["tau_b_published"])) for b in bb])))
    log(f"  LOSO drop {sy}: {loso[-1]['primary']:.4f}")
L = pd.DataFrame(loso); L.to_csv(os.path.join(out_dir, "selection_loso.csv"), index=False)
summ["loso_min"], summ["loso_max"] = float(L.primary.min()), float(L.primary.max())

json.dump(summ, open(os.path.join(out_dir, "selection_summary.json"), "w"), indent=1, default=float)
log(json.dumps(summ, indent=1, default=float))
