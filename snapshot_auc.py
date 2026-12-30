"""Pooled AUC of the full model on the first-listed and the repaired snapshot (post hoc).

The cohort, the outcome, the repository-grouped folds and the model stay fixed; only
the commit the change features are read from differs. "first_listed" is listing
position 0 in pr_commits, which a naive first-commit rule would take; "repaired" is
the paper's checkpoint, the first non-empty listed commit. Before scoring, the
repaired features are rebuilt from the raw rows and must equal the analysis matrix,
and the folds must equal its cv_fold column, so both snapshots go through one code
path. The interval is the repository-cluster bootstrap of the paper (2,000
replicates, seeded).

Reads analysis_matrix.parquet and the raw data; writes snapshot_auc.csv and changes
no existing table. Not prespecified: added after acceptance (2026-12-30).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from repository_sensitivity import FULL, STORED
from reviewability.features import aggregate_change_features
from run_analysis_v2 import REVIEWABILITY_FEATURES, clustered_bootstrap_difference, out_of_fold_predictions


def snapshot_features(commits: pd.DataFrame, details: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Change features of one listed commit per PR; a commit without file rows is an empty snapshot."""
    chosen = commits.merge(orders, on=["pr_id", "commit_order"], how="inner")[["pr_id", "sha"]]
    rows = details.merge(chosen, on=["pr_id", "sha"], how="inner")
    features = aggregate_change_features(rows).set_index("pr_id")
    return features.reindex(orders["pr_id"], fill_value=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-cohort AUC of the first-listed and repaired snapshots.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()

    m = pd.read_parquet(args.output_dir / "analysis_matrix.parquet").reset_index(drop=True)
    commits = pd.read_parquet(args.data_dir / "pr_commits.parquet", columns=["pr_id", "sha"])
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()
    details = pd.read_parquet(args.data_dir / "pr_commit_details.parquet",
                              columns=["sha", "pr_id", "filename", "status", "additions", "deletions"])
    details = details[details["pr_id"].isin(m["id"])]

    repaired = snapshot_features(commits, details, pd.DataFrame(
        {"pr_id": m["id"], "commit_order": m["opening_commit_order"].astype("int64")}))
    names = REVIEWABILITY_FEATURES
    if not np.allclose(repaired[names].to_numpy(float), m[names].to_numpy(float), equal_nan=True):
        raise RuntimeError("the rebuilt repaired snapshot differs from the analysis matrix")
    first = snapshot_features(commits, details, pd.DataFrame({"pr_id": m["id"], "commit_order": 0}))

    frame = m.copy()
    frame[names] = first[names].to_numpy(float)
    folds = np.full(len(m), -1)
    score = out_of_fold_predictions(frame, names, "high_effort", fold_out=folds)
    if not np.array_equal(folds, m["cv_fold"].to_numpy()):
        raise RuntimeError("the folds differ from the analysis matrix")
    y, stored = m["high_effort"].astype(int), m[STORED[FULL]].to_numpy()
    boot = clustered_bootstrap_difference(m, stored, score, "high_effort", args.bootstrap_replicates)
    table = pd.DataFrame([
        {"snapshot": "first_listed", "auc": roc_auc_score(y, score), "empty_snapshots": int((first["total_changes"] == 0).sum())},
        {"snapshot": "repaired", "auc": roc_auc_score(y, stored), "empty_snapshots": int((repaired["total_changes"] == 0).sum())},
        {"snapshot": "repaired_minus_first_listed", "auc": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"]},
    ])
    table["n_prs"], table["n_repos"] = len(m), m["repo_id"].nunique()
    table.to_csv(args.output_dir / "tables" / "snapshot_auc.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
