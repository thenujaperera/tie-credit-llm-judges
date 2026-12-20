"""WMT24 en-de best-of-n selection test. Implements PROTOCOL.md exactly.
Usage: python -I wmt24_select.py <wmt24_dir> <out_dir>
"""
import os, sys, json, collections, site
# -I hides user site-packages, where numpy/pandas/scipy live on this PC: add that path back explicitly
sys.path.append(site.getusersitepackages())
import numpy as np, pandas as pd
from scipy.stats import kendalltau

root, out = sys.argv[1], sys.argv[2]
PAIR = "en-de"
LOG = open(os.path.join(out, "wmt24_select.log"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

def load(p):
    d = collections.defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for line in f:
            s, v = line.rstrip("\n").split("\t")
            d[s].append(np.nan if v == "None" else float(v))
    return {k: np.array(v) for k, v in d.items()}

# ---- human
mqm = load(os.path.join(root, "human-scores", f"{PAIR}.mqm.seg.score"))
systems = sorted(s for s, v in mqm.items() if np.isfinite(v).any() and s not in ("refA", "refB"))
assert len(systems) == 17, systems
H = np.stack([mqm[s] for s in systems], 1)  # seg x sys
fin = H[np.isfinite(H)]
log("MQM raw range:", fin.min(), fin.max(), "| share <=0:", np.mean(fin <= 0).round(3))
if fin.max() > 0 and fin.min() >= 0:
    H = -H; log("MQM was a penalty (>=0): negated so higher = better")
else:
    log("MQM stored as negative penalty: already higher = better, used as is")
nseg_all = H.shape[0]
full = np.isfinite(H).all(1)
nonconst = np.zeros(nseg_all, bool); nonconst[full] = np.ptp(H[full], 1) > 0
keep = np.where(full & nonconst)[0]
log(f"segments: {nseg_all} total, {full.sum()} with all 17 MQM, {len(keep)} kept "
    f"(dropped {full.sum() - len(keep)} constant-MQM; {nseg_all - full.sum()} lack full MQM)")
H = H[keep]

docs = [l.rstrip("\n").split("\t") for l in open(os.path.join(root, "documents", f"{PAIR}.docs"), encoding="utf-8")]
doc_names = sorted({d[1] for d in docs})
assert len(doc_names) == 171, len(doc_names)
doc_idx = {n: i for i, n in enumerate(doc_names)}
seg_doc = np.array([doc_idx[docs[i][1]] for i in keep])
log("documents: 171 total,", len(np.unique(seg_doc)), "contain kept segments")

# ---- metrics
mdir = os.path.join(root, "metric-scores", PAIR)
names = sorted(f[:-10] for f in os.listdir(mdir) if f.endswith(".seg.score") and not f.startswith("sentinel"))
L1 = [n for n in names if n.endswith("-src")]
L2 = [n for n in names if n.endswith("-src") or n.endswith("-refA")]
log("L1 size", len(L1), "| L2 size", len(L2))
CONTRAST_B = "MetricX-24-Hybrid-QE-src" if "MetricX-24-Hybrid-QE-src" in names else "CometKiwi-XXL-src"
log("named contrast: gemba_esa-src vs", CONTRAST_B)
M = {}
for n in L2:
    d = load(os.path.join(mdir, n + ".seg.score"))
    X = np.stack([d[s] for s in systems], 1)[keep]
    assert np.isfinite(X).all(), n
    M[n] = X
log("MetricX-24-Hybrid-QE-src range:", M["MetricX-24-Hybrid-QE-src"].min(), M["MetricX-24-Hybrid-QE-src"].max(),
    "(mt-metrics-eval stores metrics higher = better; MetricX is stored negated)")

iu = np.triu_indices(17, 1); n0 = len(iu[0])
sh = np.sign(H[:, iu[0]] - H[:, iu[1]])
B = (sh != 0).sum(1)

def per_seg(X):
    sm = np.sign(X[:, iu[0]] - X[:, iu[1]])
    A = (sm != 0).sum(1)
    S = (sm * sh).sum(1)  # P - Q
    with np.errstate(invalid="ignore", divide="ignore"):
        tb = np.where(A > 0, S / np.sqrt(A * B), 0.0)
    d = S / B
    tr = np.where(A > 0, d * np.sqrt(B / n0), 0.0)
    tc = np.where(A > 0, tb - tr, 0.0)
    top = X == X.max(1, keepdims=True)
    pick = (H * top).sum(1) / top.sum(1)
    best = H == H.max(1, keepdims=True)
    pbest = (top & best).sum(1) / top.sum(1)
    return dict(tau_b=tb, d=d, tau_rand=tr, TC=tc, tie_share=1 - A / n0, pick_mqm=pick, p_best=pbest, topsize=top.sum(1))

PS = {n: per_seg(X) for n, X in M.items()}

# sanity check vs scipy
chk = "XCOMET-QE-src"; mx = 0.0
for i in range(len(keep)):
    t = kendalltau(M[chk][i], H[i], variant="b").statistic
    t = 0.0 if np.isnan(t) else t
    mx = max(mx, abs(t - PS[chk]["tau_b"][i]))
chk2 = "gemba_esa-src"; mx2 = 0.0
for i in range(len(keep)):
    t = kendalltau(M[chk2][i], H[i], variant="b").statistic
    t = 0.0 if np.isnan(t) else t
    mx2 = max(mx2, abs(t - PS[chk2]["tau_b"][i]))
log(f"sanity: max |tau_b - scipy kendalltau(b)| per segment: {chk} {mx:.2e}, {chk2} {mx2:.2e}")
assert mx < 1e-9 and mx2 < 1e-9

cols = ["tau_b", "d", "tau_rand", "TC", "tie_share", "pick_mqm", "p_best"]
rows = []
for n in L2:
    rows.append(dict(metric=n, board="L1+L2" if n in L1 else "L2", **{c: PS[n][c].mean() for c in cols}))
mdf = pd.DataFrame(rows).sort_values("tau_b", ascending=False)
mdf.to_csv(os.path.join(out, "wmt24_metrics.csv"), index=False)

def leader(board, key, idx):
    vals = [(PS[n][key][idx].mean(), n) for n in sorted(board)]
    m = max(v for v, _ in vals)
    return [n for v, n in vals if v == m][0]

# ---- (a)
all_idx = np.arange(len(keep)); lead_rows = []; LEAD = {}
for bname, board in (("L1", L1), ("L2", L2)):
    lt, ld = leader(board, "tau_b", all_idx), leader(board, "d", all_idx)
    pt, pd_ = PS[lt]["pick_mqm"].mean(), PS[ld]["pick_mqm"].mean()
    LEAD[bname] = (lt, ld)
    lead_rows.append(dict(board=bname, tau_b_leader=lt, d_leader=ld, same_leader=lt == ld,
                          pick_mqm_tau_b_leader=pt, pick_mqm_d_leader=pd_, diff_d_minus_tau=pd_ - pt))
    log(f"(a) {bname}: tau-b leader {lt} (pick {pt:.4f}) | d leader {ld} (pick {pd_:.4f}) | diff {pd_ - pt:+.4f}")
pd.DataFrame(lead_rows).to_csv(os.path.join(out, "wmt24_leaders.csv"), index=False)

# ---- (b)
rng = np.random.default_rng(0); split_rows = []
diffs = {"L1": [], "L2": []}; leaders_seen = {"L1": collections.Counter(), "L2": collections.Counter()}
for _ in range(500):
    perm = rng.permutation(171); tr_docs = perm[:85]
    tr = np.isin(seg_doc, tr_docs); te = ~tr
    tri, tei = np.where(tr)[0], np.where(te)[0]
    for bname, board in (("L1", L1), ("L2", L2)):
        lt, ld = leader(board, "tau_b", tri), leader(board, "d", tri)
        diffs[bname].append(PS[ld]["pick_mqm"][tei].mean() - PS[lt]["pick_mqm"][tei].mean())
        leaders_seen[bname][(lt, ld)] += 1
for bname in ("L1", "L2"):
    a = np.array(diffs[bname])
    r = dict(board=bname, n_splits=500, mean_diff=a.mean(), sd_diff=a.std(ddof=1),
             share_gt0=np.mean(a > 0), share_lt0=np.mean(a < 0), share_eq0=np.mean(a == 0))
    split_rows.append(r)
    log(f"(b) {bname}: mean diff {a.mean():+.4f} | >0 {r['share_gt0']:.3f} <0 {r['share_lt0']:.3f} =0 {r['share_eq0']:.3f}")
    log(f"    leader pairs (tau-b, d) on train halves: {leaders_seen[bname].most_common(5)}")
pd.DataFrame(split_rows).to_csv(os.path.join(out, "wmt24_splits_summary.csv"), index=False)

# ---- (c) document-cluster bootstrap
rng = np.random.default_rng(0)
segs_of = [np.where(seg_doc == j)[0] for j in range(171)]
G, X2 = "gemba_esa-src", CONTRAST_B
boot = collections.defaultdict(list)
for _ in range(2000):
    idx = np.concatenate([segs_of[j] for j in rng.integers(0, 171, 171)])
    for bname in ("L1", "L2"):
        lt, ld = LEAD[bname]
        boot[f"{bname}_diff"].append(PS[ld]["pick_mqm"][idx].mean() - PS[lt]["pick_mqm"][idx].mean())
    for k in ("pick_mqm", "tau_b", "d", "TC"):
        boot[f"contrast_{k}"].append(PS[G][k][idx].mean() - PS[X2][k][idx].mean())
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

# ---- (d)
gt = M[G] == M[G].max(1, keepdims=True)
tb_scores = np.where(gt, M[X2], -np.inf)
top2 = gt & (tb_scores == tb_scores.max(1, keepdims=True))
pick_tb = ((H * top2).sum(1) / top2.sum(1)).mean()

contrast = {
    "judge_A": G, "judge_B": X2,
    "full_data": {k: {"gemba": float(PS[G][k].mean()), "B": float(PS[X2][k].mean()),
                      "delta_gemba_minus_B": float(PS[G][k].mean() - PS[X2][k].mean())}
                  for k in ("pick_mqm", "p_best", "tau_b", "d", "tau_rand", "TC", "tie_share")},
    "bootstrap_95ci_delta_gemba_minus_B": {k: ci(boot[f"contrast_{k}"]) for k in ("pick_mqm", "tau_b", "d", "TC")},
    "bootstrap_95ci_leader_diff_d_minus_tau": {b: ci(boot[f"{b}_diff"]) for b in ("L1", "L2")},
    "decomposition_d": {"gemba_mean_top_set_size": float(PS[G]["topsize"].mean()),
                        "gemba_p_human_best": float(PS[G]["p_best"].mean()),
                        "gemba_pick_mqm_random_tiebreak": float(PS[G]["pick_mqm"].mean()),
                        "gemba_pick_mqm_ties_broken_by_B": float(pick_tb),
                        "B_pick_mqm": float(PS[X2]["pick_mqm"].mean())},
    "n_segments": int(len(keep)), "mqm_orientation": "higher = better (MQM stored as negative penalty)",
    "bootstrap_note": "leaders held fixed at full-data choices",
}
json.dump(contrast, open(os.path.join(out, "wmt24_contrast.json"), "w"), indent=2)
log("(c) CIs:", json.dumps(contrast["bootstrap_95ci_leader_diff_d_minus_tau"]), json.dumps(contrast["bootstrap_95ci_delta_gemba_minus_B"]))
log("(c/d) contrast:", json.dumps(contrast["full_data"], indent=1))
log("(d):", json.dumps(contrast["decomposition_d"], indent=1))
