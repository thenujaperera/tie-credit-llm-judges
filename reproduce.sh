#!/usr/bin/env bash
# One command to re-create every number in the paper from public inputs and cached answers. No API key, no new calls.
#   bash scripts/fetch_data.sh     # once: downloads the four published studies (+ wine data)
#   bash reproduce.sh              # re-runs everything into repro_out/ and compares with the shipped files
#   bash reproduce.sh quick        # skips the slow bootstrap re-score of the four studies (about 10 minutes)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}; X=external; O=repro_out; mkdir -p $O/{rescore,tc,geval,metric,current}
unset GEMINI_API_KEY OPENAI_API_KEY || true          # make sure nothing can call an API
step() { echo; echo "=== $* ==="; }

step "1. tiecredit tool self-tests (and the Wang et al. numbers)"
$PY -I scripts/tiecredit/test_tiecredit.py $X/wang/data/summeval.json scripts/published_rescore/tiecredit_methods.csv

step "2. Tie credit per method and leaderboards (Tables IV-VI)"
$PY -I scripts/published_rescore/tiecredit_all.py $X/geval/results $X/wang/data/summeval.json $X/shen $X/chiang/results $O/tc > $O/tc/log.txt

if [ "${1:-}" != "quick" ]; then
step "3. Pairwise re-score of the four studies with bootstrap (Tables VII and XIII-XV, Fig. 1) - slow"
$PY -I scripts/published_rescore/rescore_all.py $X/geval/results $X/wang/data/summeval.json $X/shen $X/chiang/results $O/rescore > $O/rescore/log.txt
fi

step "4. G-Eval re-score"
(cd $O/geval && $PY -I ../../scripts/geval/rescore_geval.py ../../$X/geval/results > log.txt)

step "5. 2026 Gemini Decision 1 run: replay from the cached answers (0 new requests)"
cp results_current_judge/decision_gemini-decision-1_cache.jsonl $O/current/
$PY scripts/current_judge/run_current_judge.py --judge decision --model gemini-decision-1 --aspects relevance consistency \
    --geval-dir $X/geval/results --out $O/current --max-calls 0
$PY scripts/current_judge/analyse_current_judge.py $O/current/decision_gemini-decision-1_scores.csv > $O/current/log.txt
$PY -I scripts/repro/check_gemini_cache.py results_current_judge $O/current/cache_check.json > /dev/null   # repeats, failed answers, missing scores

step "6. Appendix B: rounding ordinary models on the UCI wine data (Table XVII)"
for c in red white; do
  f=$X/wine/winequality-$c.csv; [ -f $f ] || { echo "no $f, skipping"; continue; }
  (cd $O/metric && $PY ../../scripts/metric/gen_rounding.py wine ../../$f > log_$c.txt && mv gen_rounding_wine.csv gen_rounding_$c.csv \
    && $PY ../../scripts/metric/acc_rounding.py ../../scripts/metric/gen_rounding.py wine ../../$f >> log_$c.txt && mv acc_rounding_wine.csv acc_rounding_$c.csv)
done

step "7. Table III: our tau-b against the values printed in the four papers"
$PY -I scripts/published_rescore/check_published.py $O/tc/tiecredit_methods.csv

step "7a. Leaderboard-level identity check and other correlation measures (Wang et al., Shen et al.)"
mkdir -p $O/other
$PY -I scripts/tiecredit/check_aggregation.py scripts/published_rescore/tiecredit_methods.csv scripts/published_rescore/rescore_all.csv $O/other/aggregation_check.json > $O/other/log.txt
$PY -I scripts/published_rescore/other_measures.py $X/wang/data/summeval.json $X/shen $O/other >> $O/other/log.txt
$PY -I scripts/published_rescore/power_check.py scripts/published_rescore/rescore_all.csv $O/other/power_check_topical_chat.csv >> $O/other/log.txt

step "7b. Downstream cost (best-of-16, system ranking), leaders chosen on half the documents, tie-breaking and predictors of the cost, and selection by tau-b: no API calls, about 2 minutes"
mkdir -p $O/downstream
$PY -I scripts/downstream/downstream.py $X/geval/results $X/wang/data/summeval.json $X/shen $X/chiang/results \
    scripts/published_rescore/rescore_all.csv results_current_judge/decision_gemini-decision-1_scores.csv $O/downstream > $O/downstream/log.txt
$PY -I scripts/downstream/leader_cost.py scripts/published_rescore/leaderboards.csv $O/downstream >> $O/downstream/log.txt
$PY -I scripts/downstream/select_by_tau.py $X/geval/results results_current_judge/decision_gemini-decision-1_scores.csv $O/downstream >> $O/downstream/log.txt
$PY -I scripts/downstream/predict_cost.py $O/downstream scripts/published_rescore/tiecredit_methods.csv >> $O/downstream/log.txt
# the paper's downstream tables and quoted numbers are rebuilt from these CSVs and checked in step 8
echo '{}' > $O/downstream/tables_check.json
$PY -I scripts/downstream/make_tables_downstream.py $O/downstream $O/downstream/tables_check.json > $O/downstream/claims_log.txt

if [ "${1:-}" != "quick" ]; then
step "7b2. Held-out judge selection on all 20 leaderboards, 8 rules, cluster bootstrap (frozen plan scripts/selection/PROTOCOL.md) - slow, about 10 minutes"
$PY -I scripts/selection/select_all.py $X/geval/results $X/wang/data/summeval.json $X/shen $X/chiang/results \
    results_current_judge/decision_gemini-decision-1_scores.csv scripts/published_rescore/leaderboards.csv $O/selection > /dev/null
fi

step "7c. Second benchmark: WMT24 en-de best-of-17 selection (frozen protocol in scripts/wmt24/PROTOCOL.md; no API calls)"
mkdir -p $O/wmt24
if [ -d $X/mt-metrics-eval-v2/wmt24 ]; then $PY -I scripts/wmt24/wmt24_select.py $X/mt-metrics-eval-v2/wmt24 $O/wmt24 > /dev/null; else echo "no WMT24 data, skipping"; fi

step "8. Compare everything with the shipped files and the paper tables"
$PY scripts/verify_reproduction.py $O
