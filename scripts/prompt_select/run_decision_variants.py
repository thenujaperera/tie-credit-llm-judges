"""Prompt-selection experiment on the Gemini Decisions API (gemini-decision-1): 3 scales (1-3, 1-5, 1-10) x aspect
definition on/off = 6 prompt variants, each read two ways from the SAME answer (integer = most likely rating,
prob = expected rating). s5_def is the exact request of the 2026 run, so it is answered from that run's cache.
Documents: the first N by id, as in the 2026 run. The API key is read from GEMINI_API_KEY and never written anywhere.
Free tier: the client stops cleanly at the daily quota; re-run the same command the next day to continue.
  python scripts/prompt_select/run_decision_variants.py --docs 20 --aspects relevance --max-calls 1600 \
      --geval-dir external/geval/results --seed-cache results_current_judge/decision_gemini-decision-1_cache.jsonl
  python scripts/prompt_select/run_decision_variants.py --fake --docs 3        # offline dry run
Output: <out>/scores_decision.csv (model, variant, doc, system, aspect, human, integer, prob) for analyse_prompt_select.py."""
import argparse, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "current_judge"))
from judgeclient import decisions                    # noqa: E402
from run_current_judge import DEF, LEVELS, load     # noqa: E402  (same definitions and 1-5 labels as the 2026 run)

SCALES = {3: ["1: poor", "2: fair", "3: good"], 5: LEVELS,
          10: ["1: worst"] + [str(i) for i in range(2, 10)] + ["10: best"]}
VARIANTS = {f"s{k}_{d}": (k, d == "def") for k in (3, 5, 10) for d in ("def", "nodef")}

def body(variant, asp, x):
    k, use_def = VARIANTS[variant]
    ins = f"Rate the summary from 1 (worst) to {k} (best) on this metric. " + (DEF[asp] if use_def else asp.capitalize() + ".")
    return {"input": f"Article:\n{x['source']}\n\nSummary:\n{x['system_output']}",
            "questions": {"rating": {"type": "score", "instructions": ins, "criteria": SCALES[k]}}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-decision-1"); ap.add_argument("--aspects", nargs="+", default=["relevance"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS)); ap.add_argument("--docs", type=int, default=20)
    ap.add_argument("--geval-dir", default="external/geval/results"); ap.add_argument("--out", default="results_prompt_select")
    ap.add_argument("--seed-cache", default=None, help="the 2026 run's cache, copied in once so s5_def costs no requests")
    ap.add_argument("--rpm", type=float, default=60, help="60 keeps ~750-token requests under the free tier 50,000 tokens per minute"); ap.add_argument("--max-calls", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, f"cache_{'fake-' if a.fake else ''}{a.model}.jsonl")
    if a.seed_cache and not os.path.exists(cache): shutil.copy(a.seed_cache, cache)
    client = decisions.DecisionClient(a.model, cache, rpm=0 if a.fake else a.rpm, max_calls=a.max_calls,
                                      transport=decisions.fake_transport if a.fake else decisions.http_transport)
    rows, stop = [], []
    for asp in a.aspects:
        D = load(a.geval_dir, asp); keep = set(sorted({x["doc_id"] for x in D})[: a.docs])
        jobs = [(v, x) for v in a.variants for x in D if x["doc_id"] in keep]
        def one(job):
            v, x = job
            if stop: return None
            try:
                pr = client.ask(body(v, asp, x))["answers"]["rating"]["probabilities"]
                pr = {int(i) + 1: float(p) for i, p in pr.items()}; s = sum(pr.values())
                return dict(model=a.model if not a.fake else "fake", variant=v, doc=x["doc_id"], system=x["system_id"], aspect=asp,
                            human=x["scores"][asp], integer=float(max(pr, key=pr.get)), prob=sum(k * q for k, q in pr.items()) / s)
            except decisions.OutOfCalls as e: stop.append(str(e)); return None
            except (KeyError, TypeError, ValueError, RuntimeError) as e: print("skipped one item:", str(e)[:120]); return None
        with ThreadPoolExecutor(a.workers) as ex: rows += [r for r in ex.map(one, jobs) if r]
        print(f"{asp}: {sum(r['aspect'] == asp for r in rows)} of {len(jobs)} ratings done")
    fp = os.path.join(a.out, f"scores_{'fake' if a.fake else 'decision'}.csv"); pd.DataFrame(rows).to_csv(fp, index=False)
    print("wrote", fp, "| new requests this run:", client.new_calls)
    if stop: print("STOPPED EARLY:", stop[0], "- re-run the same command later (e.g. tomorrow) to continue from the cache")

if __name__ == "__main__":
    main()
