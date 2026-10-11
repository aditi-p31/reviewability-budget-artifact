# Analysis specification and deviation log

This document records the executed analysis. It is not a preregistration; it was frozen after the schema audit and before manuscript interpretation was finalized.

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

## Revision 4 (2026-08-21) — current analysis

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
diff for 17.5% of the cohort and 51.5% of primary-outcome positives, and the v1 model partly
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
