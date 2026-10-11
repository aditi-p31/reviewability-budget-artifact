"""Sensitivity of the headline results to PRs that open on a merge-message commit (r5d).

Revision-time sensitivity analysis, not prespecified. AIDev records no commit
parents, so a commit is treated as a merge commit when its pr_commits message
begins with "Merge ". This is an attribution heuristic: messages are editable, so
it misses merges whose message was rewritten and catches ordinary commits whose
subject starts with the word ("Merge new tests into integration"), and a true
merge commit can carry conflict-resolution edits of its own. The cohort keeps the
PRs whose opening (first non-empty listed) commit is such a commit, because the
opening commit is the declared checkpoint and its rows reproduce the cohort's
opening flags exactly. This script bounds what those PRs do to the results.

Variants:
- primary: the analysis matrix as is.
- reselect: for each affected PR, the opening-checkpoint features are recomputed
  with aggregate_change_features from the first non-empty commit at or after the
  listed first commit whose message does not begin with "Merge ", and that PR's
  numeric features and gate flags are replaced in a copy of the matrix. A PR with
  no such commit keeps its primary values and is counted. Cohort membership,
  outcomes and repositories are unchanged, so the folds are unchanged (asserted).
  The later commit was not ordering-checked when the cohort was built, so the
  count of reselected commits that precede all human feedback in the timeline is
  reported alongside.
- drop: the affected PRs are removed. StratifiedGroupKFold can reassign folds
  when rows are removed, so this is a cruder check than reselect.

Before any variant is scored, the feature recomputation is shown to be exact: the
opening features of 200 unaffected PRs are rebuilt from their
opening_commit_order rows and must equal the matrix columns.

Metrics per variant: pooled ROC-AUC of the four logistic models; full minus
context and full minus size pooled differences with 2,000-replicate
repository-cluster bootstrap intervals (clustered_bootstrap_difference, seeded
with SEED); within-repository mean and median AUC (repositories with >= 10 PRs
and both classes) for the full and context-only models; matched-load global and
repository-local feedback-event coverage of the full model (local escalates
floor(0.2 n_r) per repository, global takes the top k = sum of those quotas,
ties by total changes descending); pooled gated and ungated high-effort rates;
and the any-of-five difference standardized directly to the cohort agent mix.
The paper's agent-adjusted estimator (gate_stratified.csv: fixed weights equal
to each agent's gated count, strata with >= 5 PRs per arm) is reported too.

Reads <output-dir>/analysis_matrix.parquet; writes only
<output-dir>/tables/merge_opening_sensitivity.csv (variant, metric, value,
ci_low, ci_high, n_affected; n_affected is the number of PRs whose rows the
variant changed or removed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from reviewability.features import aggregate_change_features
from run_analysis_v2 import (
    CATEGORICAL_CONTROLS,
    MODEL_FEATURES,
    SEED,
    clustered_bootstrap_difference,
    grouped_auc,
    out_of_fold_predictions,
    snapshot_ordering,
)

MERGE_PREFIX = "Merge "
# Subjects git writes itself; only used to describe how many affected PRs look like true merges.
GIT_MERGE_SUBJECTS = ("Merge branch '", "Merge pull request #", "Merge remote-tracking branch '",
                      "Merge commit '", "Merge tag '")
FULL = "Learned reviewability model"
CONTEXT = "Context-only model"
SIZE = "Size-only model"
GATES = ["hard_gate", "touches_auth", "touches_migration", "touches_ci", "touches_dependencies",
         "test_deletion_flag"]
# Every matrix column that aggregate_change_features produces for the opening checkpoint.
FEATURE_COLUMNS = list(dict.fromkeys(
    ["total_changes", "file_count", "reviewability_points", "hard_gate", "hard_gate_v1",
     "test_line_deletion_flag"] + MODEL_FEATURES[FULL]
))
PROOF_SAMPLE = 200


def oof_column(model_name: str) -> str:
    return "oof_" + model_name.lower().replace(" ", "_").replace("+", "plus")


def load_commits(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Listed commits with listing position, merge flag and non-emptiness, plus their file rows.

    commit_order and the non-empty rule (line changes summed over all file rows
    of the commit) are the ones select_opening_commits uses.
    """
    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha", "message"])
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()
    commits["is_merge"] = commits["message"].fillna("").str.startswith(MERGE_PREFIX)
    details = pd.read_parquet(
        data_dir / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "status", "additions", "deletions"],
    )
    additions = pd.to_numeric(details["additions"], errors="coerce").fillna(0).clip(lower=0)
    deletions = pd.to_numeric(details["deletions"], errors="coerce").fillna(0).clip(lower=0)
    totals = (additions + deletions).groupby([details["pr_id"], details["sha"]], sort=False).sum()
    commits = commits.merge(totals.rename("commit_line_changes").reset_index(), on=["pr_id", "sha"], how="left")
    commits["nonempty"] = commits["commit_line_changes"].fillna(0) > 0
    return commits, details


def commit_features(details: pd.DataFrame, keys: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """aggregate_change_features on the rows of one commit per PR (keys: pr_id, sha).

    Also returns how many commit/file duplicate groups tie on the largest row
    while differing in content; the pipeline's duplicate rule keeps the largest
    row, so only such ties could resolve differently on a different row subset.
    """
    rows = details.merge(keys[["pr_id", "sha"]], on=["pr_id", "sha"], how="inner")
    work = rows.assign(
        filename=rows["filename"].fillna("(unknown)").astype(str),
        line_changes=pd.to_numeric(rows["additions"], errors="coerce").fillna(0).clip(lower=0)
        + pd.to_numeric(rows["deletions"], errors="coerce").fillna(0).clip(lower=0),
    )
    top = work[work["line_changes"] == work.groupby(["pr_id", "sha", "filename"])["line_changes"].transform("max")]
    content = top[["pr_id", "sha", "filename", "status", "additions", "deletions"]].astype(str).drop_duplicates()
    ambiguous = int(content.duplicated(["pr_id", "sha", "filename"]).sum())
    return aggregate_change_features(rows).set_index("pr_id"), ambiguous


def prove_exact_recomputation(m: pd.DataFrame, commits: pd.DataFrame, details: pd.DataFrame,
                              affected: pd.Series) -> dict[str, float]:
    """Rebuild the opening features of 200 unaffected PRs and require them to equal the matrix."""
    # Half open on the first listed commit and half on a later one, so the listing
    # position logic is exercised; pandas' own seeded sampler leaves numpy's streams alone.
    pool = m[~affected]
    sample = pd.concat([
        pool[pool["opening_commit_order"] == 0].sample(PROOF_SAMPLE // 2, random_state=SEED),
        pool[pool["opening_commit_order"] > 0].sample(PROOF_SAMPLE // 2, random_state=SEED),
    ])
    keys = sample[["id", "opening_commit_order"]].merge(
        commits, left_on=["id", "opening_commit_order"], right_on=["pr_id", "commit_order"], how="left"
    )
    if keys["sha"].isna().any() or len(keys) != PROOF_SAMPLE:
        raise RuntimeError("An opening_commit_order does not resolve to exactly one listed commit")
    recomputed, ambiguous = commit_features(details, keys)
    recomputed = recomputed.reindex(sample["id"])
    stored = sample.set_index("id")
    for column in FEATURE_COLUMNS:
        new = recomputed[column].to_numpy(dtype=float)
        old = stored[column].to_numpy(dtype=float)
        if not np.array_equal(new, old, equal_nan=True):
            raise RuntimeError(f"Recomputed {column} differs from the matrix for unaffected PRs")
    return {"proof_prs_exact": len(sample), "proof_columns_exact": len(FEATURE_COLUMNS),
            "proof_ambiguous_ties": ambiguous}


def matched_load_coverage(frame: pd.DataFrame, score: np.ndarray) -> tuple[float, float, float]:
    """Load share, global coverage at the local queue's total load, and local coverage."""
    work = frame[["repo_id", "feedback_events", "total_changes"]].assign(score=np.asarray(score))
    order = ["score", "total_changes"]
    parts = []
    for _, sub in work.groupby("repo_id", sort=False):
        take = int(np.floor(len(sub) * 0.20))
        if take:
            parts.append(sub.sort_values(order, ascending=[False, False], kind="mergesort").head(take))
    local = pd.concat(parts)
    k = len(local)
    ranked = work.sort_values(order, ascending=[False, False], kind="mergesort")
    total = work["feedback_events"].sum()
    return k / len(work), float(ranked.head(k)["feedback_events"].sum() / total), float(local["feedback_events"].sum() / total)


def agent_standardized_difference(frame: pd.DataFrame, gated_mix: bool = False) -> float:
    """Gated minus ungated high-effort rate, standardized over agents.

    Default: direct standardization to the frame's agent mix. gated_mix=True is
    the gate_stratified.csv estimator (weights = each agent's gated count, strata
    with at least five PRs per arm).
    """
    diffs, weights = [], []
    for _, sub in frame.groupby("agent"):
        gated = sub["hard_gate"].astype(bool)
        n_gated, n_ungated = int(gated.sum()), int((~gated).sum())
        if gated_mix and (n_gated < 5 or n_ungated < 5):
            continue
        if n_gated == 0 or n_ungated == 0:
            continue
        diffs.append(sub.loc[gated, "high_effort"].mean() - sub.loc[~gated, "high_effort"].mean())
        weights.append(n_gated if gated_mix else len(sub))
    return float(np.average(diffs, weights=weights))


def evaluate(frame: pd.DataFrame, variant: str, n_affected: int, replicates: int,
             fold_check: np.ndarray | None = None) -> tuple[list[dict], np.ndarray]:
    frame = frame.reset_index(drop=True)
    y = frame["high_effort"].astype(int)
    rows = []

    def add(metric, value, ci_low=np.nan, ci_high=np.nan):
        rows.append({"variant": variant, "metric": metric, "value": float(value),
                     "ci_low": float(ci_low), "ci_high": float(ci_high), "n_affected": n_affected})

    add("n_prs", len(frame))
    add("n_repos", frame["repo_id"].nunique())
    add("n_high_effort", int(y.sum()))
    scores = {}
    folds = np.full(len(frame), -1)
    for model_name, features in MODEL_FEATURES.items():
        scores[model_name] = out_of_fold_predictions(frame, features, "high_effort", fold_out=folds)
        # The primary refit must reproduce the matrix's stored scores, or the variants are not comparable to it.
        if variant == "primary" and not np.array_equal(scores[model_name], frame[oof_column(model_name)].to_numpy()):
            raise RuntimeError(f"primary refit of {model_name} does not reproduce the stored out-of-fold scores")
        add(f"auc_{oof_column(model_name)[4:]}", roc_auc_score(y, scores[model_name]))
    if fold_check is not None and not np.array_equal(folds, fold_check):
        raise RuntimeError(f"{variant}: folds differ from the matrix's cv_fold")
    for label, other in (("full_minus_context", CONTEXT), ("full_minus_size", SIZE)):
        boot = clustered_bootstrap_difference(frame, scores[FULL], scores[other], "high_effort", replicates)
        add(f"auc_diff_{label}", boot["difference"], boot["ci_low"], boot["ci_high"])
        add(f"auc_diff_{label}_replicates", boot["bootstrap_replicates"])
    for model_name in (FULL, CONTEXT):
        table = grouped_auc(frame.assign(score=scores[model_name]), "score", "repo_id", "high_effort", min_group=10)
        tag = oof_column(model_name)[4:]
        add(f"within_repo_n_{tag}", len(table))
        add(f"within_repo_mean_auc_{tag}", table["roc_auc"].mean())
        add(f"within_repo_median_auc_{tag}", table["roc_auc"].median())
    load, global_cov, local_cov = matched_load_coverage(frame, scores[FULL])
    add("matched_load_share", load)
    add("coverage_global_matched_load_full", global_cov)
    add("coverage_local_full", local_cov)
    gated = frame["hard_gate"].astype(bool)
    add("gate_any5_flagged_prs", int(gated.sum()))
    add("high_effort_rate_gated", y[gated].mean())
    add("high_effort_rate_ungated", y[~gated].mean())
    add("gate_any5_pooled_diff_pp", 100 * (y[gated].mean() - y[~gated].mean()))
    add("gate_any5_agent_std_diff_pp_cohort_mix", 100 * agent_standardized_difference(frame))
    add("gate_any5_agent_adjusted_diff_pp_gated_mix", 100 * agent_standardized_difference(frame, gated_mix=True))
    return rows, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge-message opening commit sensitivity analysis.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    table_dir = args.output_dir / "tables"
    if not table_dir.is_dir():
        raise FileNotFoundError(f"{table_dir} not found; run run_analysis_v2.py first")

    m = pd.read_parquet(args.output_dir / "analysis_matrix.parquet")
    missing = set(FEATURE_COLUMNS + CATEGORICAL_CONTROLS + ["cv_fold", "opening_commit_order"]) - set(m.columns)
    if missing:
        raise ValueError(f"analysis_matrix.parquet lacks {sorted(missing)}")
    commits, details = load_commits(args.data_dir)

    opening = m[["id", "opening_commit_order"]].merge(
        commits, left_on=["id", "opening_commit_order"], right_on=["pr_id", "commit_order"], how="left"
    )
    if len(opening) != len(m) or opening["sha"].isna().any() or not opening["nonempty"].all():
        raise RuntimeError("opening_commit_order does not resolve to one non-empty listed commit per PR")
    affected_ids = opening.loc[opening["is_merge"], "id"]
    affected = m["id"].isin(affected_ids)
    in_range = commits.merge(m[["id", "opening_commit_order"]], left_on="pr_id", right_on="id")
    in_range = in_range[in_range["commit_order"] >= in_range["opening_commit_order"]]
    subjects = opening.loc[opening["is_merge"], "message"].str.split("\n").str[0]

    proof = prove_exact_recomputation(m, commits, details, affected)
    print(f"exactness proof: {proof}", flush=True)

    # Reselect: first non-empty listed commit whose message is not a merge message.
    candidates = commits[commits["pr_id"].isin(affected_ids) & commits["nonempty"] & ~commits["is_merge"]]
    reselected = candidates.sort_values(["pr_id", "commit_order"], kind="mergesort").drop_duplicates("pr_id")
    reselected = reselected.merge(m[["id", "opening_commit_order"]], left_on="pr_id", right_on="id")
    if (reselected["commit_order"] <= reselected["opening_commit_order"]).any():
        raise RuntimeError("A reselected commit does not follow the merge-message opening commit")
    new_features, ambiguous = commit_features(details, reselected)
    variant_reselect = m.copy()
    position = variant_reselect.index[variant_reselect["id"].isin(new_features.index)]
    for column in FEATURE_COLUMNS:
        values = new_features[column].reindex(variant_reselect.loc[position, "id"]).to_numpy()
        variant_reselect.loc[position, column] = values.astype(m[column].dtype)
    gate_changed = (variant_reselect.loc[affected, GATES].to_numpy() != m.loc[affected, GATES].to_numpy()).any(axis=1)
    # The cohort's ordering check covered the listed opening commit only; locate the reselected one.
    # snapshot_ordering numbers commits over the de-duplicated listing, so pass that position.
    listing = commits[["pr_id", "sha"]].drop_duplicates()
    listing["opening_commit_order"] = listing.groupby("pr_id", sort=False).cumcount()
    ordering = snapshot_ordering(args.data_dir, reselected[["id", "pr_id", "sha"]].merge(listing, on=["pr_id", "sha"]))

    variant_drop = m[~affected].copy()

    descriptive = [
        ("affected_prs", int(affected.sum())),
        ("affected_repos", m.loc[affected, "repo_id"].nunique()),
        ("affected_feedback_events", int(m.loc[affected, "feedback_events"].sum())),
        ("affected_high_effort", int(m.loc[affected, "high_effort"].sum())),
        ("affected_hard_gate", int(m.loc[affected, "hard_gate"].sum())),
        ("affected_git_default_merge_subject", int(subjects.str.startswith(GIT_MERGE_SUBJECTS).sum())),
        ("in_range_merge_message_commits", int(in_range["is_merge"].sum())),
        ("in_range_merge_message_prs", in_range.loc[in_range["is_merge"], "pr_id"].nunique()),
    ] + [(name, value) for name, value in proof.items()]
    out = [{"variant": "primary", "metric": name, "value": float(value), "ci_low": np.nan, "ci_high": np.nan,
            "n_affected": 0} for name, value in descriptive]

    primary_rows, primary_folds = evaluate(m, "primary", 0, args.bootstrap_replicates, m["cv_fold"].to_numpy())
    out += primary_rows
    print("primary done", flush=True)

    n_reselected = len(position)
    reselect_rows, _ = evaluate(variant_reselect, "reselect", n_reselected, args.bootstrap_replicates,
                                m["cv_fold"].to_numpy())
    reselect_extra = [
        ("reselected_prs", n_reselected),
        ("kept_primary_no_nonmerge_commit", int(affected.sum()) - n_reselected),
        ("reselect_ambiguous_ties", ambiguous),
        ("reselected_gate_flags_changed", int(gate_changed.sum())),
        ("affected_hard_gate_after_reselect", int(variant_reselect.loc[affected, "hard_gate"].sum())),
        ("reselected_commit_located_in_timeline", int(ordering["orderable"].sum())),
        ("reselected_commit_precedes_feedback", int(ordering["snapshot_precedes_feedback"].sum())),
        ("reselected_feedback_first", int(ordering["feedback_first"].sum())),
        ("reselected_review_unverifiable", int(ordering["review_unverifiable"].sum())),
    ]
    out += [{"variant": "reselect", "metric": name, "value": float(value), "ci_low": np.nan, "ci_high": np.nan,
             "n_affected": n_reselected} for name, value in reselect_extra] + reselect_rows
    print("reselect done", flush=True)

    drop_rows, drop_folds = evaluate(variant_drop, "drop", int(affected.sum()), args.bootstrap_replicates)
    kept_folds = primary_folds[~affected.to_numpy()]
    out += [{"variant": "drop", "metric": "rows_keeping_primary_fold", "value": float((drop_folds == kept_folds).sum()),
             "ci_low": np.nan, "ci_high": np.nan, "n_affected": int(affected.sum())}] + drop_rows

    table = pd.DataFrame(out)
    table.to_csv(table_dir / "merge_opening_sensitivity.csv", index=False)

    # Side-by-side view of the metrics every variant reports.
    shared = table[table["metric"].isin(set(r["metric"] for r in primary_rows))]
    wide = shared.pivot(index="metric", columns="variant", values="value")[["primary", "reselect", "drop"]]
    wide = wide.reindex(list(dict.fromkeys(r["metric"] for r in primary_rows)))
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.max_columns", 10,
                           "display.float_format", "{:.4f}".format):
        print(wide)
        cis = shared.dropna(subset=["ci_low"])[["variant", "metric", "value", "ci_low", "ci_high"]]
        print(cis.to_string(index=False))
        extras = table[~table["metric"].isin(wide.index)][["variant", "metric", "value"]]
        print(extras.to_string(index=False))
    print("affected agents:", m.loc[affected, "agent"].value_counts().to_dict())


if __name__ == "__main__":
    main()
