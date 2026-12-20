# WMT24 en-de selection protocol (frozen 2026-12-20, before any results)

=== PROTOCOL ===
Data: wmt24, en-de. Human = segment-level MQM (check sign; orient so higher = better and state it). Candidates = the 17 MT systems with MQM (exclude refA, refB). Groups = source segments where all 17 have MQM and MQM is not constant across them (report how many dropped). Clusters = the 171 documents (documents/en-de.docs).
Leaderboards: L1 (primary) = reference-free metrics (names ending -src), sentinels excluded. L2 (secondary) = all metrics, ref-based ones with refA only, sentinels excluded. Named contrast: gemba_esa-src vs MetricX-24-Hybrid-QE-src (if that name is absent, CometKiwi-XXL-src; say which).
Per metric, macro-averaged over segments: tau-b, Somers' d (d = (P-Q)/pairs not tied in the human score, i.e. human-separated pairs), tau_rand = d*sqrt(B/n0), TC = tau-b - tau_rand, judge tie share (A = pairs not tied by the judge, B = pairs not tied by humans, n0 = all pairs; if A = 0 set tau-b, tau_rand, TC = 0).
Selection: best-of-17 per segment, top ties broken at random -> exact expected MQM of pick = mean MQM over the tied top set; also P(human-best) = fraction of tied top set with max MQM.
(a) Full data: tau-b leader and d leader of L1 and of L2, their mean pick MQM and the difference (d-chosen minus tau-b-chosen).
(b) PRIMARY: 500 random half-splits of the 171 documents (numpy default_rng(0)); on each, choose tau-b leader and d leader on the train half, score picks on the test half; report mean difference and the share of splits with diff > 0, < 0, = 0 (same leader). For L1 and L2.
(c) Document-cluster bootstrap (2,000 resamples, default_rng(0)) 95% CI for the full-data difference and for the named contrast (pick MQM of gemba vs MetricX-QE; also delta tau-b, delta d, delta TC).
(d) Named contrast decomposition: cost from ties = expected pick under random tie-break minus pick if gemba's top ties were broken perfectly by MQM?? -> NO, use this definition instead: cost from order = MetricX pick minus (mean MQM of the systems in gemba's tied top set's best member is NOT used); simpler and pre-set: report gemba's mean top-set size, P(human-best), and the pick MQM if gemba's top ties are broken by MetricX-24-Hybrid-QE-src (a tie-breaker independent of human scores).
If tau-b and d choose the same leader, report that; it is a valid result.
=== END ===

## Implementation notes (interpretations fixed before running)
- (d): only the final "simpler and pre-set" definition is implemented.
- (b): train half = floor(171/2) = 85 documents from a random permutation, test = the other 86.
- (c): the leaders are the full-data leaders from (a), held fixed; each bootstrap resample recomputes their pick-MQM difference.
- Leader ties (equal macro score) go to the first metric in alphabetical order.
