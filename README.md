# Replication package: Triage Is Not Authority

Replication package for the paper "Triage Is Not Authority: Dual-Control Reviewability
Budgets for Coding-Agent Pull Requests" by Aditi Patodiya, accepted at the Agentic AI for
Software Engineering Track of SANER 2027.

## Contents

- `run_analysis_v2.py` — main pipeline. Produces every table, figure, and summary
  behind the paper's results (cohort construction, snapshot repair, four models under
  repository-grouped cross-validation, within-repository and within-agent evaluation,
  policy simulations including oracle and matched-capacity rows, gate analysis and
  queue overlap, bootstrap intervals). It also writes the checkpoint-ordering record
  (`snapshot_ordering.csv`: whether each candidate PR's opening commit was located in
  the timeline and precedes the first human feedback event) and the gate-emergence
  table (`gate_emergence.csv`).
- `robustness_addenda.py` — learner robustness (gradient-boosted trees) and the
  80/20 chronological-split replication (paper Section V-B).
- `revision_addenda.py` — agent-stratified gate contrasts with cluster-bootstrap CIs,
  paired within-repository inference and Holm-corrected pooled increments, coverage
  CIs, per-repository coverage decomposition, per-repository local refits, the
  dual-control policy simulation (paper Table VI), size-threshold baselines, gate
  prevalence among instant merges, the single-source attribution models and
  outcome-threshold robustness (paper Table III), the 90% cluster-bootstrap interval for the full-minus-context AUC difference (`equivalence_tost.csv`, kept under its original name),
  and the repository-adjusted gate contrast.
- `repository_sensitivity.py` — post-review sensitivity checks: leave-one-repository-out
  gate enrichment, results without the repository that holds most test-deletion flags,
  results with Copilot PRs removed from the evaluation, coverage by type of feedback event
  (formal reviews, inline comments, issue comments), and the gated and ungated rates at the
  same agent mix. Run it after the scripts above.
- `snapshot_auc.py` — pooled AUC of the full model on the first-listed and the repaired
  snapshot, with cohort and folds fixed. Needs the raw data.
- `run_analysis.py` — the superseded v1 pipeline (first-listed-commit snapshot),
  retained because the paper's Section V-A quantifies the v1 hazard against it.
- `reviewability/features.py` — pure, unit-tested feature module (path taxonomies,
  topology features, both gate variants). Tests in `tests/`.
- `results/` and `results_v2/` — frozen v1 and v2 outputs: `summary.json`, all CSV
  tables, figures, and the per-PR analysis matrices (`analysis_matrix.parquet`), so
  every number in the paper can be checked without re-downloading the raw data.
- `analysis_protocol.md` — the analysis specification and deviation log, including
  the v1-to-v2 revision record.
- `make_architecture_figure.py` — draws Figure 1 (`results_v2/figures/dual_control_architecture.png`).
- `check_layout.py` — layout gate for the compiled paper (margin, column-overflow and
  collision checks; needs `pymupdf`).
- `download_aidev.sh` — fetches the pinned AIDev snapshot (about 596 MB) and prints
  SHA-256 digests. The raw data is CC BY 4.0 upstream and is not redistributed here;
  the pipeline verifies digests against `results_v2/tables/data_manifest.csv` before
  running.

## Reproduce

Python 3.12 is required (the pinned wheels do not build on older interpreters; on macOS
`python3` is often the system 3.9, so call the 3.12 interpreter explicitly).

```bash
python3.12 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
bash download_aidev.sh data/raw
./venv/bin/python -m pytest -q
./venv/bin/python run_analysis_v2.py --data-dir data/raw --output-dir results_v2
./venv/bin/python robustness_addenda.py --data-dir data/raw --output-dir results_v2
./venv/bin/python revision_addenda.py --data-dir data/raw --output-dir results_v2
./venv/bin/python merge_opening_sensitivity.py --data-dir data/raw --output-dir results_v2
./venv/bin/python repository_sensitivity.py --data-dir data/raw --output-dir results_v2
./venv/bin/python snapshot_auc.py --data-dir data/raw --output-dir results_v2
./venv/bin/python make_architecture_figure.py
```

All pipelines are seeded (SEED=42); results reproduce exactly.

## Where each paper claim lives

| Paper location | Source file(s) |
|---|---|
| Sec. IV-B cohort flow and Sec. IV-C ordering | `results_v2/summary.json` (`cohort_flow`), `snapshot_ordering.csv` |
| Sec. V-A fixed-cohort snapshot contrast and AUC (post hoc) | `snapshot_contrast.csv`, `snapshot_contrast_transitions.csv`, `snapshot_auc.csv` |
| Sec. V-D gate emergence (ever-triggered, merge commits excluded by message) and Sec. VII opening-on-merge sensitivity | `gate_emergence.csv`, `gate_emergence_opening_on_merge.csv`, `merge_opening_sensitivity.csv` (from `merge_opening_sensitivity.py`) |
| Table I (cohort by agent) | `agent_descriptives.csv` |
| Table II (model performance, within-repo, GBM) | `model_performance.csv`, `within_repo_auc_summary.csv`, `learner_robustness.csv` |
| Table III (attribution models; outcome thresholds) | `decomposition_models.csv`, `outcome_thresholds.csv` |
| Sec. V-B inference (cluster-bootstrap intervals, 90% interval, paired, by size, temporal split) | `auc_increment_bootstrap.csv`, `pooled_increment_pvalues.csv`, `equivalence_tost.csv`, `within_repo_paired.csv`, `within_repo_by_size.csv`, `within_agent_auc.csv`, `within_agent_within_repo_auc.csv`, `temporal_split.csv`, `robustness_checks.csv` |
| Table IV (policy utility incl. oracle, size baselines) | `policy_simulation.csv`, `per_repo_policy_simulation.csv`, `minh_baselines.csv`, `matched_capacity_global.csv`, `coverage_ci.csv` |
| Sec. V-C decomposition and local refits | `per_repo_decomposition.csv`, `local_refit.csv`, `local_refit_summary.csv`, `local_refit_by_size.csv`, `within_repo_subset_summary.csv`, `local_matched_random.csv`, `local_policy_sensitivity.csv`, `learner_oof_scores.csv`, `count_target_models.csv` |
| Table V (gates, adjusted diffs, repository-adjusted row, queue overlap) | `gate_analysis.csv`, `gate_stratified.csv`, `gate_repo_adjusted.csv`, `gate_queue_overlap.csv`, `gate_enrichment.csv` |
| Sec. V-D instant merges and gate emergence | `instant_merge_gates.csv`, `gate_emergence.csv` |
| Sec. V-B to V-D single-repository checks, Sec. V-D rates at the same agent mix, Sec. V-E ever-gated share, Sec. VII Copilot and formal-review checks | `repository_sensitivity.csv` |
| Table VI (dual-control simulation) | `dual_control_sim.csv` |
| Sec. V-A v1 hazard numbers | `results/summary.json`, `results/analysis_matrix.parquet` |

All paths are under `results_v2/tables/` unless stated otherwise.

## License

Code and generated tables: MIT (see LICENSE). AIDev source data: CC BY 4.0, cited in
the paper and not redistributed.
