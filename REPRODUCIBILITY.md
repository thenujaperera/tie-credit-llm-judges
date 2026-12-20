# Reproducibility log

This log answers task 1 of the internal review (provenance and reproducibility). It records what was re-run, from
which inputs, with which software, what matched, what did not, and why. No API key was set and no model was called.

## 1. The run

| Item | Value |
|---|---|
| Date | 20 December 2026 |
| Code | branch `selection-all`, commit `408d54f`, checked out fresh into an empty folder (a git worktree), plus the fix in `b8da434` (section 5) |
| Command | `bash reproduce.sh` (full mode, including the slow bootstrap re-score and the 20-leaderboard selection test) |
| Time | 18 minutes 26 seconds (13:05 to 13:24 UTC) on a cloud Linux container |
| Python | 3.13.18 (Linux 6.18) |
| Packages | numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, matplotlib 3.11.2, scikit-learn 1.9.1 (the versions pinned in `requirements.txt`) |
| API keys | `reproduce.sh` unsets `GEMINI_API_KEY` and `OPENAI_API_KEY`; the 2026 run is replayed from its cache with a call cap of 0 |

## 2. Inputs

Third-party inputs are not redistributed here. `scripts/fetch_data.sh` downloads them. These are the versions used:

| Input | Source | Version used | Licence |
|---|---|---|---|
| G-Eval outputs and SummEval release | github.com/nlpyang/geval | commit `6f84404c` (3 Feb 2024) | LICENSE file in repository |
| Wang et al. outputs | github.com/krystalan/chatgpt_as_nlg_evaluator | commit `982e7867` (8 Mar 2023) | no licence file; we download and do not redistribute |
| Shen et al. outputs | github.com/DAMO-NLP-SG/LLM_summeval | commit `bd7dde15` (20 Mar 2024) | no licence file; we download and do not redistribute |
| Chiang and Lee outputs | github.com/d223302/A-Closer-Look-To-LLM-Evaluation | commit `90084422` (9 Oct 2023) | no licence file; we download and do not redistribute |
| UCI Wine Quality (Appendix B) | archive.ics.uci.edu/static/public/186 | as served | CC BY 4.0 |
| WMT24 metrics task (Section V-L) | data.statmt.org/wmt26/mt-metrics-eval-v2.tgz (the old Google Cloud link now returns 403) | downloaded 20 Dec 2026 | see WMT24 terms |

SHA-256 of the files the main results depend on:

```
b109068754e58722f7e50f1bef70cf121eb34c9015fc3486f51bc5b8e3e3ec81  external/geval/data/summeval.json
1be28070b8cb00cd634fc6ff3acf63704e634470288ca63dc84eb8a3fead8f60  external/wang/data/summeval.json
1be28070b8cb00cd634fc6ff3acf63704e634470288ca63dc84eb8a3fead8f60  external/shen/summeval.json  (same file as Wang's)
d79a7cfc73e23ac103cfd70c41931d616a08e1da82ec296dbd9d751c3eefe4f4  results_current_judge/decision_gemini-decision-1_cache.jsonl
ac79cb92813d29bec5df8faf54466243291892723fdc25bd1dedcff0eb786fd3  results_current_judge/decision_gemini-decision-1_scores.csv
```

## 3. The 2026 Gemini Decision 1 cache

Checked by `scripts/repro/check_gemini_cache.py` (output: `results_current_judge/cache_check.json`).

| Count | Value |
|---|---|
| Summary-aspect pairs scored | 3,200 (1,600 relevance, 1,600 consistency), each (document, system, aspect) once, none missing |
| Distinct prompts | 3,092 (54 summaries per aspect are word-for-word copies of another system's summary for the same article) |
| Cache records | 3,156 |
| Extra records | 64, from 59 prompts (54 asked twice, 5 asked three times) |
| Repeats with an identical response | 59 of 59 (every probability identical) |
| Failed answers or malformed probabilities | 0 |

Why there are repeats: the run used 4 parallel workers. When two workers reached copies of the same summary before
the first answer had been written to the cache, both sent the request. Every repeated record belongs to a duplicated
summary, all repeats fall within 6 seconds of each other, and 57 of 59 are within 3 records of each other in the file.

Which record is used: the client reads the cache in file order into a table keyed by the request hash, so the last
record of a repeated prompt is used. Because all repeats are identical, the first, the last or any record gives the
same scores. This also means the service returned the same answer to the same prompt within seconds; we did not test
whether it does so days later.

The 30-document Gemini 3.5 Flash-Lite pilot (archived, not reported in the paper) has 477 records for 467 distinct
prompts; 3 of its 9 repeated prompts got different answers, so that generative model was not fully repeatable at
temperature 0. Nothing in the paper uses it.

## 4. What matched

`reproduce.sh` compares every fresh output with the shipped file and rebuilds the paper's tables from the fresh files.

| Paper part | Script(s) | Result |
|---|---|---|
| Wang et al. numbers, tool self-tests | `scripts/tiecredit/` | reproduced exactly |
| Tables 4-6: tie credit per method, leaderboards, 9 of 20 leaders change | `scripts/published_rescore/` | OK |
| Tables 7, 13-15, Fig. 1: pairwise re-score of the four studies (204 comparisons, bootstrap) | `scripts/published_rescore/` | OK (Fig. 1 compared by eye) |
| G-Eval re-score | `scripts/published_rescore/` | OK |
| Table 16: 2026 run, 3,200 scores replayed from cache, 0 new requests | `scripts/current_judge/` | OK |
| Tables 8-12: downstream cost, cross-fit, tie-breaking, predictors | `scripts/downstream/` | OK (equal to 1e-9) |
| 20-leaderboard held-out selection test | `scripts/selection/select_all.py` | OK after the fix in section 5 |
| Table 3 and all other paper tables rebuilt from fresh CSVs | `scripts/verify_reproduction.py` | OK |

Skipped in this run because the cloud container cannot reach the hosts:
- Appendix B wine rows (UCI host blocked). The wine rounding CSVs for red and white were re-created byte-for-byte
  on 20 Dec 2026 when the clinical example was removed (PR 22).
- WMT24 (statmt host blocked). It was run on the first author's own computer on 20 Dec 2026 under the frozen plan
  in `scripts/wmt24/PROTOCOL.md`; its outputs are in `results_wmt24/`.

## 5. What did not match, and the fix

The first fresh run differed from the shipped files in three outputs of the new 20-leaderboard test
(`groups` for Chiang and Lee SummEval consistency, 95 vs 96; the bootstrap limits; the leave-one-system-out values).
Cause: Chiang and Lee's released files miss a few outputs (1,570 to 1,600 of 1,600 per released SummEval file; 353 to 360 of
360 per Topical-Chat file), and not the same ones for every prompt variant. So in some documents the methods of a
leaderboard rated different candidate sets, and the code chose which method's human scores to use for dropping
constant groups by Python set order, which changes from run to run.

Fix (commit `b8da434`): every method of a leaderboard is scored only on the outputs that all its methods rated,
matched by system id, in a fixed order. Two fresh runs then gave byte-identical files, and the comparison reported
"everything reproduced". The numbers barely moved: primary +0.043 [+0.022, +0.055] before, +0.043 [+0.021, +0.054]
after; leave-one-system-out 0.022-0.048 before, 0.023-0.048 after. The deviation is recorded in
`scripts/selection/PROTOCOL.md`.

The same gap in Chiang and Lee's files also affects the older pairwise best-of-n comparisons in
`scripts/downstream/downstream.py` (Tables 8-12), which do not align candidate sets. These outputs are deterministic
(they matched), but the methods compared do not always pick from the same outputs. Re-computed with aligned sets,
the 100 Chiang and Lee comparisons change by at most 0.028 (median 0); 2 small differences change sign (-0.004 to
+0.014 and -0.004 to +0.013), neither among the τ-b vs d disagreements, and the 3 Chiang and Lee disagreements keep
their sign. No leaderboard whose leader changes is from Chiang and Lee. Aligned for paper v38 (PR 26); a second clean full run of `reproduce.sh` on 20 Dec 2026 then reported "everything reproduced".

## 6. Known differences from the published papers (Table 3)

These are differences between our scoring of the released outputs and the values printed in the original papers.
They were already disclosed and do not come from this reproduction.
- Wang et al. and Chiang and Lee: every checked value within 0.004.
- Shen et al.: 21 of 24 within 0.004. GPT-4 coherence and relevance (0.373 and 0.361 ours; 0.361 and 0.373
  published) look transposed (not confirmed with the authors). GPT-3.5 rating-prompt coherence: 0.349 vs 0.312.
- G-Eval: the released outputs give a mean τ-b of 0.448 against the published 0.418, so they may come from a
  different run; the paper studies the released outputs.

## 7. Still to do

- Merge PRs 21 to 24 in order, make a GitHub release, and archive it on Zenodo (v1.2.0) so the paper can cite one
  DOI for exactly this code.
- A co-author runs `bash scripts/fetch_data.sh && bash reproduce.sh` on their own computer and signs off
  (the review's task 7).
