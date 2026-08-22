# Replication package: Triage Is Not Authority

Anonymized replication package for the SANER 2027 submission
"Triage Is Not Authority: Dual-Control Reviewability Budgets for Coding-Agent Pull Requests."

## Contents

- `run_analysis_v2.py` — main pipeline. Produces every table, figure, and summary
  behind the paper's results (cohort construction, snapshot repair, four models under
  repository-grouped cross-validation, within-repository and within-agent evaluation,
  policy simulations including oracle and matched-capacity rows, gate analysis and
  queue overlap, bootstrap intervals).
- `robustness_addenda.py` — learner robustness (gradient-boosted trees) and the
  80/20 chronological-split replication (paper Section V-B).
- `revision_addenda.py` — agent-stratified gate contrasts with cluster-bootstrap CIs,
  paired within-repository inference and Holm-corrected pooled increments, coverage
  CIs, per-repository coverage decomposition, per-repository local refits, the
  dual-control policy simulation (paper Table V), size-threshold baselines, and gate
  prevalence among instant merges.
- `run_analysis.py` — the superseded v1 pipeline (first-listed-commit snapshot),
  retained because the paper's Section V-A quantifies the v1 hazard against it.
- `reviewability/features.py` — pure, unit-tested feature module (path taxonomies,
  topology features, both gate variants). Tests in `tests/`.
- `results/` and `results_v2/` — frozen v1 and v2 outputs: `summary.json`, all CSV
  tables, figures, and the per-PR analysis matrices (`analysis_matrix.parquet`), so
  every number in the paper can be checked without re-downloading the raw data.
- `analysis_protocol.md` — the analysis specification and deviation log, including
  the v1-to-v2 revision record.
- `download_aidev.sh` — fetches the pinned AIDev snapshot (about 596 MB) and prints
  SHA-256 digests. The raw data is CC BY 4.0 upstream and is not redistributed here;
  the pipeline verifies digests against `results_v2/tables/data_manifest.csv` before
  running.

## Reproduce

Python 3.12.

```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
bash download_aidev.sh data/raw
./venv/bin/python -m pytest -q
./venv/bin/python run_analysis_v2.py --data-dir data/raw --output-dir results_v2
./venv/bin/python robustness_addenda.py --data-dir data/raw --output-dir results_v2
./venv/bin/python revision_addenda.py --data-dir data/raw --output-dir results_v2
```

All pipelines are seeded (SEED=42); results reproduce exactly.

## Where each paper claim lives

| Paper location | Source file(s) |
|---|---|
| Table I (cohort by agent) | `results_v2/tables/agent_descriptives.csv` |
| Table II (model performance, within-repo, GBM) | `model_performance.csv`, `within_repo_auc_summary.csv`, `learner_robustness.csv` |
| Table III (policy utility incl. oracle, size baselines) | `policy_simulation.csv`, `per_repo_policy_simulation.csv`, `minh_baselines.csv`, `matched_capacity_global.csv` |
| Table IV (gates, adjusted diffs, queue overlap) | `gate_analysis.csv`, `gate_stratified.csv`, `gate_queue_overlap.csv` |
| Table V (dual-control simulation) | `dual_control_sim.csv` |
| Sec. V-A v1 hazard numbers | `results/summary.json`, `results/analysis_matrix.parquet` |
| Sec. V-B inference (paired, Holm, temporal split) | `within_repo_paired.csv`, `pooled_increment_pvalues.csv`, `temporal_split.csv` |
| Sec. V-C decomposition and local refits | `per_repo_decomposition.csv`, `local_refit_summary.csv`, `subset208.csv` |
| Sec. V-D instant merges | `instant_merge_gates.csv` |

## License

Code and generated tables: MIT (see LICENSE). AIDev source data: CC BY 4.0, cited in
the paper and not redistributed.
