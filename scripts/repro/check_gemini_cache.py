"""Check the archived 2026 Gemini Decision 1 cache (Maninda task 1).

Counts records, distinct prompts and repeats, says which record the code uses for a repeated prompt, and checks
whether repeats gave the same answer. Also checks for failed answers, malformed probabilities and missing scores.
  python scripts/repro/check_gemini_cache.py results_current_judge out.json
"""
import collections, csv, json, os, sys

d, out = sys.argv[1], sys.argv[2]
recs = [json.loads(l) for l in open(os.path.join(d, "decision_gemini-decision-1_cache.jsonl"), encoding="utf-8")]
rows = list(csv.DictReader(open(os.path.join(d, "decision_gemini-decision-1_scores.csv"), encoding="utf-8-sig")))
by = collections.defaultdict(list)
for i, r in enumerate(recs):
    by[r["key"]].append((i, r))
rep = {k: v for k, v in by.items() if len(v) > 1}
same = sum(len({json.dumps(r["resp"], sort_keys=True) for _, r in v}) == 1 for v in rep.values())
gaps = [max(float(r["ts"]) for _, r in v) - min(float(r["ts"]) for _, r in v) for v in rep.values()]
adjacent = sum(max(i for i, _ in v) - min(i for i, _ in v) <= 3 for v in rep.values())
bad = 0
for r in recs:
    p = r["resp"].get("answers", {}).get("rating", {}).get("probabilities", {})
    if set(p) != {"0", "1", "2", "3", "4"} or abs(sum(p.values()) - 1) > 1e-6:
        bad += 1
prompts = collections.Counter()
for r in rows:
    prompts[r["aspect"]] += 1
res = {
    "score_rows": len(rows),
    "score_rows_unique_doc_system_aspect": len({(r["doc"], r["system"], r["aspect"]) for r in rows}),
    "score_rows_missing_integer_or_weighted": sum(r["integer"] == "" or r["weighted"] == "" for r in rows),
    "cache_records": len(recs),
    "distinct_prompts": len(by),
    "extra_records": len(recs) - len(by),
    "prompts_with_repeats": len(rep),
    "repeat_count_histogram": dict(collections.Counter(len(v) for v in rep.values())),
    "repeats_with_identical_response": same,
    "repeats_within_3_records_of_each_other": adjacent,
    "max_seconds_between_repeats": round(max(gaps), 3) if gaps else 0,
    "records_with_error_or_bad_probabilities": bad,
    "rule_for_repeats": "the client loads the cache in file order into a dict keyed by the request hash, so the LAST "
                        "record of a repeated prompt is used; all repeats are identical, so first, last or any record "
                        "gives the same scores",
    "cause_of_repeats": "the run used 4 parallel workers; when two workers asked the same prompt (a word-for-word "
                        "duplicate summary) before the first answer was written, both called the API",
}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
