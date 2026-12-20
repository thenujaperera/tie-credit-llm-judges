# Held-out judge selection on all leaderboards: frozen plan (20 Dec 2026)

Answers Maninda's review tasks 3 and 4. Written and committed BEFORE the analysis is run. Inputs are the released
outputs already loaded by scripts/downstream/downstream.py (no API calls). Report every result, including unfavourable ones.

## Panels
- **Main panel: all 20 leaderboards** in scripts/published_rescore/leaderboards.csv (16 published + 4 G-Eval proxy),
  not only the 9 whose leader changes. Methods per leaderboard as in tiecredit_methods.csv.
- **Separate panel:** the two 2026 Gemini Decision 1 aspects (integer vs weighted read-out), reported apart.
- **Shen et al.:** the published-style pooled τ-b is kept, and a within-document version (τ-b computed per document and
  averaged, like the other studies) is added as a second panel.
- Groups: documents (SummEval) or contexts (Topical-Chat) on which all methods of the leaderboard have outputs and the
  human ratings are not constant. Counts of dropped groups are reported.

## Selection rules (each picks one method per leaderboard on the training half)
1. τ-b as the study computed it (published style; pooled for Shen)
2. τ-b, zero-extended macro average (τ-b⁰)
3. Somers' d (macro)
4. τ_rand (macro)
5. Spearman ρ (macro)
6. acc* (Deutsch et al., group-by-item; ε tuned on the training half only)
7. Direct utility: mean best-of-n human rating of the method's picks on the training half
8. Random method (expected value = mean over methods)
Ties between methods on a rule are broken by alphabetical method name.

## Use and outcomes (test half)
- Best-of-n per group, judge's top ties broken at random (exact: mean human rating of the tied top set).
- Outcomes: mean human rating of the pick; P(pick is human-best) (fraction of tied top set that is human-best);
  regret (best human rating minus pick); **normalized gain** = (pick − random pick) / (best − random pick), averaged
  over groups, so leaderboards on different rating scales can be averaged.

## Splits
- 500 random half-splits (seed 0) of **SummEval document ids, shared across all SummEval studies**, and separately
  of Topical-Chat contexts. Same splits for every rule.

## Primary endpoint (fixed now)
- Mean over the 20 leaderboards of the held-out normalized gain of rule 3 (d) minus rule 1 (τ-b as published),
  averaged over the 500 splits.
- 95% interval: cluster bootstrap that resamples SummEval document ids jointly across studies and Topical-Chat
  contexts separately (1,000 resamples, seed 1), re-running the whole cross-fit inside each resample with 20 splits each.
- Secondary (descriptive): the same contrast for every other rule vs rule 1, and d vs direct utility; per-leaderboard
  results with Holm correction over the 20 leaderboards for the d vs τ-b contrast.

## Sensitivity (descriptive)
- Leave-one-system-out on the primary endpoint (system roster otherwise treated as fixed).
- The 9 changed leaderboards only (the earlier analysis) vs the 11 unchanged.

## Table 12 (prediction of the cost)
- Comparison-level bootstrap intervals are removed and the table is labelled descriptive; add a baseline that uses
  only the size of the tied top set; keep the leave-one-study-out failure in the text.

## Not done
No new model calls; no new human ratings; no change to rules, endpoint or splits after seeing results.

## Deviation found during the clean reproduction (20 Dec 2026, after the first results)
A fresh run of `reproduce.sh` gave slightly different numbers. Cause: Chiang & Lee's released files miss a few
outputs (1,570 to 1,600 of 1,600 per released SummEval file), and not the same ones for every prompt variant, so in some
documents the methods of a Chiang leaderboard rated different candidate sets; which method's human scores were used
to drop constant groups depended on Python's set order, which changes from run to run. Fix (a bug fix, not a change
of rules, endpoint or splits): every method of a leaderboard is now scored only on the outputs that all its methods
rated, matched by system id, in a fixed order. Results were re-run with this fix and checked to be identical under
different hash seeds. Pre-fix: primary +0.043 [+0.022, +0.055], LOSO 0.022-0.048. After the fix: +0.043 [+0.021, +0.054], LOSO 0.023-0.048; no conclusion changed.
