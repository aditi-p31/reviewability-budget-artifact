# Analysis specification and deviation log

This document records the executed analysis. It is not a preregistration; it was frozen after the schema audit and before manuscript interpretation was finalized.

## Camera-ready (2026-12-15) — repository and agent sensitivity

Post-review additions, not prespecified, made after the reviews asked for a
leave-one-repository-out check of the test-deletion result. No earlier number changed
(`analysis_matrix.parquet` and every existing table are byte-identical); one script,
`repository_sensitivity.py`, writes one new table, `repository_sensitivity.csv`.

1. Protocols. "stored" keeps the primary out-of-fold scores and removes rows from the
   evaluation only; "refit" removes the rows first, then reassigns folds and refits.
2. Dominant repository, identified by rule (most test-deletion PRs): 4,200 Codex PRs,
   20.4% of the cohort, no human feedback event, 501 of the 802 test-deletion flags.
   Held out, it is scored from other repositories in its language, where 20.3% of the
   training PRs are high effort. Without it within-Codex AUC is 0.521 (full) and 0.448
   (context-only), stored scores, against 0.368 and 0.314.
3. Results without it. Refit pooled AUC: agent-only 0.779, context-only 0.785, full
   0.796; full minus context +0.011 (95% CI 0.003-0.019), an interval that excludes
   zero where the full-cohort one (+0.006) includes it. Matched-load coverage, global
   against local: 46.0% and 16.3% on stored scores, 47.8% and 15.9% after the refit,
   random 15.0%, load 15.5%.
4. Gate enrichment without it, stored then refit. Local test deletion 2.66x
   (2.23-3.04) and 3.65x (3.19-4.07); local any-of-five 1.51x (1.33-1.70) and 1.39x
   (1.21-1.57); global any-of-five 1.19x (0.99-1.39) and 1.18x (0.97-1.36), intervals
   that include 1 where the full-cohort one (1.04-1.55) does not; global test deletion
   1.60x (1.13-2.10) and 1.84x (1.28-2.37). Removing any other single repository
   leaves local test deletion at 3.53-3.56x and local any-of-five at 1.90-1.98x.
5. Copilot PRs removed from the evaluation, stored scores: within-repository median of
   the full model 0.552 over 120 repositories; matched-load coverage 48.9% global
   against 18.9% local; without the dominant repository as well, 35.8% against 18.9%.
6. PRs that ever trigger a gate are 22.1% of the cohort (4,556), against 17.6% at the
   opening checkpoint. This is a share of PRs; the dual-control simulation was not
   re-run at later checkpoints.
7. Added 2026-12-24, post hoc: matched-load coverage counted separately for formal review
   submissions, inline review comments and issue comments. The rankings and queues are
   unchanged; only the events counted differ. Full cohort, global against local (random):
   formal reviews 54.7% and 16.8% (15.2%), inline comments 59.8% and 17.4% (15.4%), issue
   comments 57.8% and 13.7% (14.2%).
8. Added 2026-12-24: the two high-effort rates behind the agent-adjusted any-of-five
   contrast, both at the agent mix of the gated PRs: 22.0% gated, 22.2% ungated. Their
   difference is the -0.23 pp already in `gate_stratified.csv`.
9. Added 2026-12-30, post hoc (`snapshot_auc.py`, `snapshot_auc.csv`): with cohort, folds and
   model fixed, the full model reaches pooled AUC 0.8130 on the first-listed snapshot and
   0.8125 on the repaired one (difference -0.0005, 95% CI -0.0046 to 0.0048). The paper now
   quotes this pair; it earlier quoted the v1 pipeline's 0.813, whose cohort differs.
10. Note on the opening-on-merge check (Revision 5d): of the 32 re-selected checkpoints, 29
    precede all human feedback in the timeline and 3 do not (`merge_opening_sensitivity.csv`).

## Revision 5 (2026-10-10) — after the third external review

Four corrections, decided before their results were seen, then one full rerun.

1. Checkpoint ordering (`run_analysis_v2.py`, `snapshot_ordering`). The timeline's
   `reviewed` events carry no actor, so the earlier filter compared the opening
   commit only with comments. Reviews are now attributed to `pr_reviews`
   positionally where the per-PR counts agree; comments and reviews present in
   the source tables but absent from the timeline are bracketed by timestamp
   against the stamped events on either side of the opening commit row. PRs with
   attributable human non-author feedback at or before the snapshot are excluded
   as feedback-first (443, of which 297 Copilot); PRs where an unattributable
   review or a source-only timestamp inside the bracket could precede the
   snapshot are excluded as unverifiable (93). Cohort: 20,819 -> 20,624 PRs,
   2,222 -> 2,209 repositories; `snapshot_ordering.csv` carries the three-way
   classification and `summary.json` the counts.
2. Within-agent AUC (`within_agent_auc.csv`). Out-of-fold scores from five fold
   models were previously pooled before computing within-agent AUC; fold 0 has a
   different class mix, which distorted the Codex figure. Each row's fold is now
   recorded (`cv_fold` in the analysis matrix) and within-agent AUC is computed
   inside each fold and averaged with pair weights; the pooled value is kept as
   `roc_auc_pooled`.
3. Gate emergence (`gate_emergence.csv`). The earlier computation dropped commit
   identity and kept the largest row per PR/file. Gates are now evaluated on the
   cumulative diff against the PR base (files summed over commits from the
   opening checkpoint onward; files added and later removed within the PR are
   dropped), with the opening checkpoint reproducing the cohort flags exactly.
   Share of final-gated PRs whose first gate appears after the opening commit:
   32.4% (authentication 56.9%).
4. Repository-local enrichment null (`gate_enrichment.csv`,
   `local_matched_random.csv`). The local queue escalates floor(0.2 n_r) PRs per
   repository, so the null is now random selection at each repository's own quota
   rather than a uniform rate, with repository-cluster intervals; the global queue
   is unchanged.
Headline effects: pooled full 0.812 (agent-only 0.811, context-only 0.806);
within-repository median 0.556 over 195 repositories; matched-capacity global
coverage 57.1% against 16.3% local; any-of-five global miss 73.7%; combined-policy
cost 31.6 points at a 20% global budget. Every direction from Revision 4 held.

### Revision 5 follow-up (2026-10-10, after an independent re-read of the repaired passages)

Three additions and two corrections, each decided before its result was seen;
`run_analysis_v2.py`, `robustness_addenda.py` and `revision_addenda.py` re-run end to
end. Every previously reported number reproduced exactly (`analysis_matrix.parquet`
byte-identical; only the tables named below changed).

1. Local refits scored in-fold (`local_refit.csv`, `local_refit_summary.csv`,
   `local_refit_by_size.csv`). The per-repository refit pooled out-of-fold scores from
   up to five fold models before computing AUC, the fold mixing that item 2 of
   Revision 5 removed from the within-agent AUC; the transferred score for a
   repository comes from a single fold model, so the comparison was asymmetric.
   `local_auc` is now the pair-weighted in-fold AUC; the pooled value is kept as
   `local_auc_pooled_folds`. Full-feature refits: 0.562 against 0.562 for the
   transferred model (paired p = 0.99; previously 0.546, p = 0.36); by band, 10-19
   PRs -0.019 (p = 0.41), 20-49 -0.026 (p = 0.48), 50+ +0.084 (0.596 vs 0.513,
   p = 0.010, Holm-adjusted 0.03). The crossover at 50 or more PRs stands; most of
   the small-repository deficit was the artifact.
2. Within-agent AUC restricted to within-repository pairs
   (`within_agent_within_repo_auc.csv`), pair-weighted over each agent's repositories
   with both classes. Inside Codex repositories the full model scores 0.505 and the
   context-only model 0.500, so the sub-chance within-agent values (0.368, 0.314)
   are repository composition inside the agent.
3. Raw size, ranked descending, as an unfitted within-repository reference
   (`within_repo_auc.csv`, model `Raw size (descending)`; `within_repo_auc_summary.csv`):
   median 0.549, mean 0.542 over the 195 evaluation repositories, against 0.480 for
   the fitted linear size model, whose pooled direction runs against the local one.
4. Global enrichment interval (`gate_enrichment.csv`, global rows): repository-cluster
   bootstrap in which the global queue is re-ranked within each resample; any-of-five
   1.32x, 95% CI 1.04-1.55. The per-repository rows are unchanged.
5. Ordering diagnostic (`snapshot_ordering.csv`, columns
   `review_cites_commit_before_listing` and `review_cites_opening_commit_before_listing`;
   `summary.json` cohort_flow): 232 retained PRs contain a review that cites a commit
   before that commit's first listed `committed` entry (an earlier hand count against
   the last listing gave 233); none involves the opening commit.

Paper wording in the same pass: the Holm-adjusted bootstrap p-values from
`pooled_increment_pvalues.csv` (0.09 full vs size, 0.10 full vs context) are now cited;
the coefficient qualifier reads "languages that occur in five or fewer repositories"
(Zig 3, Mojo 1, Solidity 5 cohort repositories); and "no learned policy" became "no
fitted change-feature model", since the context-only model's within-repository order is
the descending-size tie-break.

### Revision 5c (2026-10-11): local-policy sensitivity analysis and gate-lifecycle fix

After a fourth external review of the revision-5 build. Two additions and one
correction; `run_analysis_v2.py`, `robustness_addenda.py` and `revision_addenda.py`
re-run end to end, `analysis_matrix.parquet` byte-identical, every previously
reported number unchanged except the two gate_emergence cells named in item 3.

1. Local-policy sensitivity analysis (revision-time, NOT prespecified;
   `learner_oof_scores.csv`, `count_target_models.csv`, new rows in
   `local_matched_random.csv`, `local_policy_sensitivity.csv`). The review showed
   that the paper's own gradient-boosted learner (Table I) gains locally where the
   logistic full model does not, so the universal statement "no fitted
   change-feature model pulls clear of random selection locally" was wrong.
   Out-of-fold scores on the primary folds (StratifiedGroupKFold on high_effort,
   grouped by repository, seed 42) are now stored for the HGB classifier
   (hgb_full) and for HistGradientBoostingRegressor(loss="poisson") fit to the
   feedback-event count with the same preprocessing (poisson_full,
   poisson_context). Repository-local coverage at the floor(0.2 n_r) quotas,
   matched random 15.03%: logistic full 16.26% (+1.23 pp, CI -0.10 to 2.69);
   GBM full 17.65% (+2.62, CI 1.06 to 4.28); Poisson full 17.81% (+2.79, CI
   1.22 to 4.51); Poisson context 18.43%; raw size descending 18.47% (+3.44, CI
   1.96 to 5.02). Paired differences from raw size: GBM -0.82 pp (CI -3.00 to
   1.45), Poisson full -0.65 (CI -2.62 to 1.43), logistic full -2.21 (CI -4.30
   to -0.04). Global coverage at the same load (k = 3,392): logistic 57.13%,
   GBM 55.28%, Poisson full 55.91%, Poisson context 57.97%; the global/local gap
   is 37.6 to 40.9 points for every learned model. Intervals reuse the
   repository-cluster resamples of the matched-random block.
2. `within_repo_auc.csv` and the "Context (=tie-break)" label: the context-only
   score is constant within each of the 2,035 single-agent repositories, where
   its local order is exactly raw size descending; in the 174 multi-agent
   repositories the agent term ranks first. The paper's table row now reads
   "Context + tie-break".
3. Gate-emergence lifecycle (`gate_emergence.csv`, `tests/test_gate_emergence.py`).
   A base file that was removed, re-added and removed again was dropped from the
   final cumulative diff because "added at any point" was read as PR-created
   (witness: PR 2776604195, Footer.test.js). The rule is now rename-aware first
   status: a file is PR-created when its first in-range status is "added", or
   "renamed" followed by a later "added" at the same path (the renamed-in
   content left before the re-add); PR-created files that end removed are
   dropped, all others kept. A plain first-status rule would wrongly flag PR
   2831659682 (renamed-in test file re-added and removed while the original is
   restored by a revert); the rename-aware rule changes exactly one PR. The
   duplicate-row sort is now stable (mergesort; 19 tied CLAUDE.md groups, no
   label change). Final-state counts: hard_gate 1,710 of 5,284 (32.36%, was
   5,283), touches_auth 582 of 1,022 (56.95%), opening mismatches 0. New
   ever-triggered columns (gate present after any commit from the opening one):
   hard_gate ever 5,349, first after opening 1,728 (32.31%), gated at some
   checkpoint but not in the final diff 65; touches_auth 1,041 / 588 (56.48%) /
   19. Limitation: pr_commit_details has no previous_filename, so rename sources
   are invisible; a renamed-in path that ends removed without a re-add counts as
   a removed file. Eight unit tests cover the lifecycle cases and check the
   commit-by-commit replay against a brute-force prefix evaluation.

Paper wording in the same pass: the abstract and introduction name the full
model's agent and language controls; the Holm sentence gives the upper
confidence limits of the full-model increments (about 0.015 AUC) rather than a
cap on "any" increment; RQ3 reports the logistic, gradient-boosted, count-objective
and raw-size results separately.

### Revision 5d (2026-10-11): merge-aware gate history, fixed-cohort snapshot contrast, opening-on-merge sensitivity

After a fifth external review of the 5c build and our own verification of it. One
correction and two post hoc additions; the four scripts re-run end to end;
`analysis_matrix.parquet`, `summary.json` and every model, policy and gate table are
byte-identical. Only `gate_emergence.csv` changed (new layout), plus new tables.

1. Gate history (`gate_emergence.csv`, `tests/test_gate_emergence.py`). Two problems
   with the Revision 5 reconstruction. (a) The "final cumulative diff" summed line
   counts per file, so a file modified and then exactly reverted stayed in the final
   diff; a bounded diagnostic that cancels 223 complete inverse patch pairs (gate
   paths, 128 PRs) moves the final-state any-gate count from 5,284 to 5,249 and the
   emergence share from 32.36% to 32.31%, and patch composition cannot decide about
   19% of gate paths, so the final state is not exactly recoverable from this data.
   (b) Larger: merge commits inside PR histories (AIDev records no parents) carried
   the base branch's changes into the PR's history, so gates "emerged" that the PR
   never touched. The reported estimand is now the ever-triggered one: a gate counts
   when it holds in the cumulative diff after some commit from the opening one
   onward, which is exact for the recorded commit rows, with merge commits excluded
   by message (a commit whose message begins with "Merge "; an attribution heuristic
   that can miss merges and catch ordinary commits, and merge commits can carry
   conflict-resolution edits). The opening commit is always kept so the opening
   flags reproduce the cohort exactly (0 mismatches). 4,347 merge-message commits in
   2,439 PRs are excluded; 44 cohort PRs open on a merge-message commit. Primary
   (merge_excluded): hard_gate ever 4,556, first triggered after the opening commit
   935 (20.5%); touches_auth 662 / 209 (31.6%). Unfiltered (all_commits) rows are
   kept beside them: 5,349 / 1,728 (32.3%) and 1,041 / 588 (56.5%). The final-state
   columns remain as `_approx` diagnostics (reversals not cancelled). The paper's
   earlier "32.4%" and "56.9%" were the unfiltered final-state figures. Three tests
   added (merge rows excluded but not the opening commit; exact reversal keeps the
   ever trigger; the all_commits variant reproduces the previous counts).
2. Fixed-cohort snapshot contrast (post hoc; `snapshot_contrast.csv`,
   `snapshot_contrast_transitions.csv`). Holding the 20,624-PR cohort, the outcome
   and the five-gate taxonomy fixed, the first-listed snapshot gives high-feedback
   rates of 15.659% (gated, 2,976 PRs) vs 18.280% (ungated), the repaired snapshot
   21.983% (3,621) vs 17.032%: the pooled contrast reverses because 644 Copilot PRs
   and 1 Cursor PR with empty first commits move from ungated to gated (330 of them
   high-effort); 3,000 empty first-listed snapshots hold 1,749 of 3,692 positives.
   Per-agent contrasts are unchanged except Copilot. This replaces the historical
   v1-vs-v2 comparison in the paper; the v1 record stays below.
3. Opening-on-merge sensitivity (`merge_opening_sensitivity.py`,
   `merge_opening_sensitivity.csv`). For the 44 PRs whose opening commit is a
   merge-message commit (88 feedback events, 9 positives), the checkpoint was
   re-selected as the first non-empty non-merge commit (32 PRs; 12 have none) with
   cohort and folds fixed: pooled AUCs differ by less than 0.0001 (full 0.8125,
   context 0.8061), full-minus-context +0.0064 [-0.0002, 0.0147] vs +0.0063
   [-0.0003, 0.0146], within-repository full median 0.557 vs 0.556, matched global
   coverage 56.91% vs 57.13%, local 16.27% vs 16.26%, agent-adjusted any-of-five
   contrast -0.22 vs -0.23 pp. A drop-the-44 variant re-partitions the folds and is
   reported as a cruder check. The declared cohort is retained; the paper discloses
   the heuristic and the sensitivity in Threats.

Paper wording in the same pass: contribution 2 names the coverage metric and the
3.4-point raw-size gain; the "compensatory score" bridge gives way to the direct
queue-overlap evidence; "mean within-repository AUC" labelled; RQ3 paragraph split;
the 65-PR final-diff sentence removed.

## Revision 4 (2026-08-21) — superseded by Revision 5

The primary cohort now requires that the opening snapshot verifiably precedes any human
feedback, so that every feature is checkpoint-visible before the outcome can begin. AIDev has
no commit timestamps, but `pr_timeline` preserves GitHub's event order (229,900 timestamped
events, four adjacent pairs out of order within a PR). `run_analysis_v2.py` locates each
candidate PR's opening commit among the `committed` events by hash and compares its row with
the first `commented` or `reviewed` event by a `User` account other than the PR author; inline
review comments belong to a review and become visible when it is submitted, so `reviewed`
covers their timing. Per-PR record: `results_v2/tables/snapshot_ordering.csv`.

Cohort flow (`results_v2/summary.json`, `cohort_flow`): 33,596 agent PRs; 31,284 closed;
9,546 instant merges excluded; 21,738 closed non-instant; 460 without a non-empty listed
commit excluded (16 with no commit rows); 21,278 candidates entering the ordering step;
118 unorderable (opening commit not located) and 341 feedback-before-snapshot PRs (271 of
them Copilot) excluded; **final cohort 20,819 PRs from 2,222 repositories**, 18.3% high effort.

Additions decided before their results were seen (dated log in this file):
single-source attribution models (agent-only, language-only, change-only) and outcome
thresholds of 1/2/3/5 events (`decomposition_models.csv`, `outcome_thresholds.csv`);
a 90% cluster-bootstrap interval for the full-minus-context AUC difference
(`equivalence_tost.csv`; the paper reports it descriptively, without an equivalence claim); gate emergence after the opening commit (`gate_emergence.csv`;
only emergence counts are reported, gates are evaluated at the checkpoint by design);
repository-adjusted gate contrast with repository fixed effects (`gate_repo_adjusted.csv`);
dual-control escalation simulation under global and repository-local queues
(`dual_control_sim.csv`). A final-diff gate evaluation was run and is not reported because it
conditions on post-review diff content. Headline results before and after the cohort change
moved by at most 0.01 AUC and one coverage point; every direction held.

## Revision 2 (2026-08-10) — SANER 2027 version

An internal review of the v1 analysis found that 96.8% of Copilot pull requests open with a
zero-line "Initial plan" commit, so the v1 "first listed commit" snapshot described an empty
diff for 17.5% of the cohort and 49.1% of primary-outcome positives (2,083 of
4,239; this entry first said 51.5%, which is Copilot's share of those positives), and the v1 model partly
learned agent identity rather than change properties (within-repository out-of-fold AUC ≈ 0.57).
The v1 hard-gate contrast (11.1% vs 21.0%) also reversed within four of five agent strata
(Simpson's paradox driven by the same artifact), the coded gate did not match the described
five-gate policy, and the manuscript overstated the cohort repository count (2,807; actual 2,337).

Revision 2 (`run_analysis_v2.py`) changes, decided before observing v2 results:

1. Opening snapshot = first NON-EMPTY listed commit; PRs with no non-empty commit are excluded
   and counted. Subcohorts `opened_by_first_commit` (identical to v1 definition) and
   `opened_by_later_commit` are reported separately.
2. New context-only baseline (agent + language, no diff features) to quantify how much
   discrimination is contextual base rate rather than change signal.
3. Within-repository (repos with ≥10 cohort PRs and both classes) and within-agent
   out-of-fold AUC reported for all models; per-repository escalation-queue policy simulation
   added alongside the global queue.
4. Hard gate v2 = any of five independent triggers (auth, migration, CI, dependencies,
   test deletion), matching the described policy; v1 compound gate retained for comparison;
   per-agent gate breakdowns reported. Auth path taxonomy widened (authentication,
   authorization, login, password, sso, saml, jwt, secrets, acl). `test_deletion_flag` now
   requires a removed test file or net test-line shrinkage; the v1 any-deleted-line flag is
   kept as `test_line_deletion_flag`.
5. Static-points policy: tie-break disclosed (descending total changes) and two alternative
   tie-breaks reported (ascending size, random) at every capacity.
6. Cluster bootstrap raised to 2,000 replicates; three comparisons (full vs size, full vs
   context, size vs context); exact CI bounds reported. Cohort repository count recorded.
7. The primary >=2-events outcome is now also evaluated on every sensitivity cohort; the
   single-commit cohort is retained but labeled as conditioning on a post-outcome variable.

## Historical v1 record (superseded; kept for the Section V-A hazard comparison)

### Research questions (v1)

1. How well do checkpoint-visible size and context signals identify agent pull requests with high observed human-feedback effort on held-out repositories?
2. Do change-topology and path signals add useful discrimination beyond size, agent, and repository language?
3. At fixed escalation capacities, how much observed human-feedback activity do candidate policies cover?
4. Can predicted review effort substitute for noncompensatory risk gates?

### Dataset and cohort (v1)

- Dataset: AIDev, CC BY 4.0
- Pinned revision: `4c65121fd48b495017d725014fe0e4cdb4b599e5`
- Raw files are not redistributed; `download_aidev.sh` and `results/tables/data_manifest.csv` reproduce the snapshot.
- Primary cohort: closed pull requests excluding merges completed in under 60 seconds, with usable first-commit file detail.
- Primary N (v1): 21,722 pull requests from 2,337 repositories (the 2,807 figure counts repositories in the source snapshot, not the cohort). Superseded by the Revision 4 cohort above.
- Strict sensitivity cohort: 11,400 one-commit pull requests.

### Outcomes (v1)

- Human event: dataset `user_type == User` and event user is not the pull-request author.
- Feedback-event count: issue comments + formal review submissions + inline review comments.
- Primary binary endpoint: at least two feedback events (4,239 pull requests; 19.5%).
- Sensitivities: any feedback and any formal human review.

### Snapshot decision (v1)

AIDev has commit identifiers but no commit timestamps. Aggregating every commit would incorporate changes that may follow review. The primary analysis therefore uses file details for the first listed commit as a conservative opening-snapshot proxy. The one-commit cohort is the strict check because its observed topology is not mixed with later commits. The manuscript does not describe the proxy as a reconstructed opening diff.

### Models (v1)

- Fixed logistic regression; no hyperparameter search.
- Five-fold stratified group cross-validation by repository.
- Model 1: log changes, log files, agent, repository language.
- Model 2: Model 1 plus module count, normalized module entropy, concentration, file-type diversity, path depth, and added/deleted-file fractions.
- Model 3: Model 2 plus test/documentation/source ratios, generated-file fraction, sensitive-path flags, code-without-test, and test-deletion flags.

### Evaluation (v1)

- ROC-AUC, average precision, Brier score.
- Precision, recall, and observed feedback-event coverage at 5%, 10%, 20%, and 30% escalation capacity.
- 500-replicate repository-cluster bootstrap for the full-model versus size-model AUC difference.
- No causal language for policy simulation.

## Deviations and negative results

- An unfitted global additive-points policy was retained as a negative baseline. It failed to concentrate feedback and is not recommended for deployment.
- Path-based hard gates showed lower observed review effort. They are therefore treated as policy controls, not effort predictors or validated security-risk labels.
- The final architecture separates capacity estimation from risk authority rather than combining both into one score.

## Deviation log addendum (2026-09-18)

- Repository fixed-effects gate contrast: the earlier implementation demeaned the outcome
  and the gate indicator within repository but entered the agent indicators raw, which is
  not the within estimator the paper describes. Corrected to a full within transformation
  (all regressors demeaned within repository, cluster-robust by repository; identical to
  explicit repository dummies). Any-of-five contrast moves from +0.35 pp [-1.13, 1.82] to
  +0.20 pp [-1.27, 1.67]; conclusion unchanged (`gate_repo_adjusted.csv`).
- The paper no longer states a formal equivalence (TOST) claim for the full and context-only
  models; the 90% interval in `equivalence_tost.csv` is reported descriptively, and the
  Holm-adjusted bootstrap p-values in `pooled_increment_pvalues.csv` remain in the artifact
  but are not cited in the paper.
- `snapshot_ordering.csv` semantics restated: the ordering is row-order consistency within
  AIDev's preserved timeline, not wall-clock verification; repository language is crawl-time
  metadata used only as a context control.
- Local refits (RQ3), 2026-09-24: the per-repository refit now includes the agent
  indicators that vary within the repository, matching the controls carried by the
  transferred model (repository language is constant within a repository). Under the
  matched comparison, full-feature local refits average AUC 0.541 against 0.564 for
  the transferred model (paired Wilcoxon p = 0.16); by history band, 10-19 PRs -0.064
  (p = 0.023), 20-49 PRs -0.023 (p = 0.56), 50+ PRs +0.067 (p = 0.022). The earlier
  change-feature-only refit gave 0.534 with the same band pattern. Direction and
  conclusions unchanged; the paper's deployment advice is stated as a shadow-mode
  comparison rather than a blanket transfer directive.
