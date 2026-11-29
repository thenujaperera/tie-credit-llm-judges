"""Do the leaders of the Wang et al. and Shen et al. comparisons change under other correlation measures?
Usage: python other_measures.py <wang_summeval.json> <shen_dir> <out_dir>
Wang et al. (summary level): per-document correlation over the 16 system summaries, averaged over documents.
Shen et al. (dataset level): one correlation over all (document, system) pairs pooled.
Measures: Kendall tau-b, Spearman rho, Pearson r (undefined groups skipped, the authors' filter), Somers' D."""
import ast, json, os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr, pearsonr
wang_fp, shen_dir, out_dir = sys.argv[1:4]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rescore_all.py")).read()
tree = ast.parse(src); ns = {"re": __import__("re"), "WORDS": ["one", "two", "three", "four", "five"]}
for node in tree.body:   # reuse the authors' answer parsers exactly as rescore_all.py defines them
    if isinstance(node, ast.FunctionDef) and node.name in ("rts", "mcq", "star"):
        exec(compile(ast.Module([node], []), "rescore_all.py", "exec"), ns)
rts, mcq, star = ns["rts"], ns["mcq"], ns["star"]

def one(p, h):
    p, h = np.asarray(p, float), np.asarray(h, float)
    if np.ptp(h) == 0: return None                       # human constant: no group
    n0 = len(p) * (len(p) - 1) / 2
    cp = np.unique(p, return_counts=True)[1]; ch = np.unique(h, return_counts=True)[1]
    A, B = n0 - (cp * (cp - 1) / 2).sum(), n0 - (ch * (ch - 1) / 2).sum()
    if np.ptp(p) == 0: return dict(tau=np.nan, rho=np.nan, r=np.nan, D=0.0)
    t = kendalltau(p, h).statistic
    return dict(tau=t, rho=spearmanr(p, h).statistic, r=pearsonr(p, h).statistic, D=t * np.sqrt(A / B))

def level(groups, pooled):
    if pooled:
        p = np.concatenate([g[0] for g in groups]); h = np.concatenate([g[1] for g in groups]); return one(p, h)
    rows = [x for x in (one(*g) for g in groups) if x]
    return {k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]}

W = json.load(open(wang_fp)); rows = []
metrics = ['rouge1_f', 'rouge2_f', 'rougel_f', 'bert_score_f', 'mover_score', 'prism_src_hypo', 'bart_score_src_hypo', 'bart_score_cnn_src_hypo', 'bart_score_para_src_hypo']
for asp in ['coherence', 'relevance', 'consistency', 'fluency']:
    for name in ["chatgpt_" + asp] + metrics:
        G = [(np.array([s["scores"][name] for s in W[d]["sys_summs"].values()], float),
              np.array([s["scores"][asp] for s in W[d]["sys_summs"].values()], float)) for d in W]
        rows.append(dict(study="Wang et al.", aspect=asp, method="ChatGPT stars" if name.startswith("chatgpt") else name, **level(G, False)))
S = json.load(open(f"{shen_dir}/summeval.json"))
MIDS = ["M8", "M9", "M10", "M11", "M12", "M13", "M14", "M15", "M17", "M20", "M22", "M23"]
for asp in ['coherence', 'consistency', 'fluency', 'relevance']:
    for model, tag in (("gpt-4-0314", "GPT-4"), ("gpt-3.5-turbo-0301", "ChatGPT")):
        for post, fn in (("rts", rts), ("mcq", mcq), ("stareval", star), ("altrts", rts), ("altmcq", mcq)):
            sc, ok = {}, True
            for mid in MIDS:
                fp = f"{shen_dir}/{model}/{mid}/{asp}_{post}.txt"
                if not os.path.exists(fp): ok = False; break
                for line in open(fp):
                    o = json.loads(line); sc[(o["id"], mid)] = fn(o["resp"])
            if not ok: continue
            G = [(np.array([sc[(d, m)] for m in MIDS]), np.array([S[d]["sys_summs"][m]["scores"][asp] for m in MIDS], float))
                 for d in S if all((d, m) in sc for m in MIDS)]
            rows.append(dict(study="Shen et al.", aspect=asp, method=f"{tag} {post}", **level(G, True)))
R = pd.DataFrame(rows); os.makedirs(out_dir, exist_ok=True); R.to_csv(f"{out_dir}/other_measures.csv", index=False)
# leader per study and aspect under each measure; for Wang the claim is about ChatGPT stars versus the nine metrics
out = []
for (st, asp), g in R.groupby(["study", "aspect"], sort=False):
    lead = {k: g.loc[g[k].idxmax(), "method"] for k in ("tau", "rho", "r", "D")}
    row = dict(study=st, aspect=asp, **{"leader_" + k: v for k, v in lead.items()})
    row["same_leader_all"] = len(set(lead.values())) == 1; row["tau_leader_equals_rho_leader"] = lead["tau"] == lead["rho"]
    out.append(row)
    if st == "Wang et al.":
        c = g[g.method == "ChatGPT stars"].iloc[0]; o = g[g.method != "ChatGPT stars"]
        for k in ("tau", "rho", "r", "D"): row["chatgpt_beats_all_" + k] = bool((c[k] > o[k].max()))
        row["best_other_by_tau"] = o.loc[o.tau.idxmax(), "method"]
pd.DataFrame(out).to_csv(f"{out_dir}/other_measures_leaders.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(out).to_string())
