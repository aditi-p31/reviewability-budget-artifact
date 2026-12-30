"""Sensitivity of the results to single repositories and to the Copilot stratum.

Post-review sensitivity analysis, not prespecified: it was added for the
camera-ready version, after the reviews asked for a leave-one-repository-out
check of the test-deletion result. One repository holds most of the cohort's
test-deletion flags. It is identified by rule (dominant_repository: the
repository with the most test_deletion_flag PRs; a tie is an error), and neither
its identifier nor its name is written or printed.

Protocols (column protocol):
- stored: the primary out-of-fold scores and folds of analysis_matrix.parquet
  (oof_*, cv_fold). Rows are removed from the evaluation only, so the models that
  scored the remaining PRs were still trained on the removed ones.
- refit: the rows are removed first, then the folds are reassigned and the models
  refit on what is left with out_of_fold_predictions.
- descriptive: counts and rates that use no model score.

Variants (column variant):
- primary: the full cohort. Before anything is written, its values are required
  to equal the tables the pipeline already produced (check_against_tables), and
  a refit on the full cohort is required to reproduce the stored scores, so every
  other variant differs from the paper only by the rows it removes.
- dominant_repository: facts about that repository, including the scores it and
  the other Codex PRs received in the fold where it was held out.
- without_dominant (stored and refit), without_copilot (stored),
  without_copilot_and_dominant (stored).
- leave_one_out_other: the lowest and highest local-queue enrichment over the
  removals of every other single repository, stored scores. n_prs and n_repos
  describe the cohort left by the removal that gives the value.

Metrics: pooled ROC-AUC, and full minus context with a 2,000-replicate
repository-cluster bootstrap interval (clustered_bootstrap_difference); mean and
median within-repository AUC (repositories with >= 10 PRs and both classes);
within-Codex AUC computed inside each fold and pair-weighted
(same_fold_grouped_auc); feedback-event coverage of the full model in the
repository-local queue (floor(0.2 n_r) per repository), in the global queue at
the same total load, and of random selection at the same per-repository quotas,
repeated for formal review submissions, inline review comments and issue comments
counted alone (the rankings and queues do not change, only the events counted);
and gate enrichment in both queues for any of the five gates and for test
deletions. Enrichment, its nulls and its intervals are those of
gate_enrichment.csv: the local null is random selection within each repository at
its quota, and intervals resample repositories through count vectors drawn from
np.random.default_rng(SEED) over the sorted repository ids. "missed" is the share
of a gate's PRs outside the queue.

The primary variant also records the two high-effort rates behind the agent-adjusted
any-of-five contrast of gate_stratified.csv, both at the agent mix of the gated PRs.

The share of PRs that ever trigger a gate is read from gate_emergence.csv (later
merge-message commits excluded). It is a share of the cohort, not a simulated
gate load.

Reads <output-dir>/analysis_matrix.parquet and, for the checks and the
ever-gated count, existing files in <output-dir>/tables; writes only
<output-dir>/tables/repository_sensitivity.csv (variant, protocol, metric, value,
ci_low, ci_high, n_prs, n_repos).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from revision_addenda import B, GATES, OOF, coverage_at
from run_analysis_v2 import (
    CATEGORICAL_CONTROLS,
    REVIEWABILITY_FEATURES,
    SEED,
    clustered_bootstrap_difference,
    grouped_auc,
    out_of_fold_predictions,
    same_fold_grouped_auc,
)

CAPACITY = 0.20
FULL = "full"
CONTEXT = "context"
AGENT = "agent_only"
STORED = {FULL: OOF["Full model"], CONTEXT: OOF["Context-only model"]}
CODEX = "OpenAI_Codex"
COPILOT = "Copilot"
GATE_NAMES = ("any_of_five", "test_deletion_flag")
EVENT_TYPES = {"formal_reviews": "human_reviews", "inline_comments": "human_inline_comments",
               "issue_comments": "human_issue_comments"}


def dominant_repository(frame: pd.DataFrame):
    """The repository with the most test-deletion PRs; an undefined or tied maximum is an error."""
    flags = frame["test_deletion_flag"].astype(bool).groupby(frame["repo_id"]).sum()
    leaders = flags.index[flags == flags.max()]
    if flags.max() == 0 or len(leaders) != 1:
        raise ValueError("No single repository has the most test-deletion PRs")
    return leaders[0]


def ranked_positions(frame: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """Row positions from highest to lowest score, ties by total changes descending, then row order."""
    keys = pd.DataFrame({"score": np.asarray(score), "total_changes": frame["total_changes"].to_numpy()})
    return keys.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort").index.to_numpy()


def local_queue(frame: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """Boolean mask of the top floor(0.2 n_r) PRs of each repository."""
    order = ranked_positions(frame, score)
    repos = frame["repo_id"].iloc[order].reset_index(drop=True)
    by_repo = repos.groupby(repos)
    selected = np.zeros(len(frame), dtype=bool)
    selected[order] = by_repo.cumcount().to_numpy() < np.floor(by_repo.transform("size").to_numpy() * CAPACITY)
    return selected


def global_queue(frame: pd.DataFrame, score: np.ndarray, size: int) -> np.ndarray:
    """Boolean mask of the top ``size`` PRs of the whole frame."""
    selected = np.zeros(len(frame), dtype=bool)
    selected[ranked_positions(frame, score)[:size]] = True
    return selected


def repository_totals(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Sum of ``values`` per repository, in sorted repository-id order."""
    return pd.Series(np.asarray(values, dtype=float)).groupby(frame["repo_id"].to_numpy()).sum().to_numpy()


def quota_share(frame: pd.DataFrame) -> np.ndarray:
    """p_r = floor(0.2 n_r) / n_r per repository, in sorted repository-id order."""
    sizes = frame.groupby("repo_id").size().to_numpy()
    return np.floor(sizes * CAPACITY) / sizes


def repository_resamples(n_repos: int, replicates: int) -> np.ndarray:
    """Cluster-bootstrap count vectors over the sorted repository ids, as in gate_enrichment.csv."""
    rng = np.random.default_rng(SEED)
    return np.stack([np.bincount(rng.integers(0, n_repos, n_repos), minlength=n_repos)
                     for _ in range(replicates)]).astype(float)


def interval(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def local_enrichment(frame: pd.DataFrame, score: np.ndarray, gate: str, resamples: np.ndarray) -> dict[str, float]:
    """Gated PRs in the local queue over the number expected from random selection at each repository's quota."""
    flags = frame[gate].astype(bool).to_numpy()
    gated = repository_totals(frame, flags)
    selected = repository_totals(frame, flags & local_queue(frame, score))
    expected = quota_share(frame) * gated
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = interval((resamples @ selected) / (resamples @ expected))
    return {"enrichment": float(selected.sum() / expected.sum()), "ci_low": low, "ci_high": high,
            "missed": float(1 - selected.sum() / gated.sum())}


def global_enrichment(frame: pd.DataFrame, score: np.ndarray, gate: str, resamples: np.ndarray) -> dict[str, float]:
    """Share of the gated PRs in the global 20% queue over that queue's realized capacity.

    Each replicate re-ranks the resampled cohort and takes its top 20%.
    """
    order = ranked_positions(frame, score)
    flags = frame[gate].astype(bool).to_numpy(float)[order]
    size = int(np.floor(len(frame) * CAPACITY))
    share = flags[:size].sum() / flags.sum()
    repo_index = np.unique(frame["repo_id"].to_numpy(), return_inverse=True)[1][order]
    boot = []
    for counts in resamples:
        weight = counts[repo_index]
        cumulative = np.cumsum(weight)
        cut = int(np.searchsorted(cumulative, np.floor(CAPACITY * cumulative[-1]), side="right"))
        total = (weight * flags).sum()
        if cut and total:
            boot.append(((weight[:cut] * flags[:cut]).sum() / total) / (cumulative[cut - 1] / cumulative[-1]))
    low, high = interval(np.asarray(boot))
    return {"enrichment": float(share / (size / len(frame))), "ci_low": low, "ci_high": high,
            "missed": float(1 - share)}


def leave_one_out_enrichment(frame: pd.DataFrame, score: np.ndarray, gate: str) -> pd.Series:
    """Local-queue enrichment after removing each repository in turn, indexed by repository id.

    The local queue ranks inside repositories, so removing one leaves every other
    repository's selection unchanged and only its own terms drop out of the ratio.
    """
    flags = frame[gate].astype(bool).to_numpy()
    selected = repository_totals(frame, flags & local_queue(frame, score))
    expected = quota_share(frame) * repository_totals(frame, flags)
    ids = np.sort(frame["repo_id"].unique())
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series((selected.sum() - selected) / (expected.sum() - expected), index=ids)


def matched_load(frame: pd.DataFrame, score: np.ndarray, resamples: np.ndarray,
                 events_column: str = "feedback_events") -> dict[str, float]:
    """Feedback-event coverage of the local queue, the global queue at the same load, and quota-matched random.

    events_column selects what is counted; the queues never depend on it.
    """
    events = frame[events_column].to_numpy(float)
    local = local_queue(frame, score)
    matched = global_queue(frame, score, int(local.sum()))
    events_r = repository_totals(frame, events)
    local_r = repository_totals(frame, events * local)
    random_r = quota_share(frame) * events_r
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = interval((resamples @ local_r) / (resamples @ events_r)
                             - (resamples @ random_r) / (resamples @ events_r))
    return {"load_share": float(local.mean()),
            "global": float(events[matched].sum() / events.sum()),
            "local": float(events[local].sum() / events.sum()),
            "random": float(random_r.sum() / events_r.sum()),
            "gain_ci_low": low, "gain_ci_high": high}


def gated_mix_rates(frame: pd.DataFrame, gate: str) -> tuple[float, float]:
    """High-effort rates of gated and ungated PRs, both at the agent mix of the gated PRs.

    Their difference is the pooled agent-adjusted contrast of gate_stratified.csv when
    every agent has both gated and ungated PRs.
    """
    gated = frame[gate].astype(bool)
    mix = frame.loc[gated, "agent"].value_counts(normalize=True)
    ungated_rates = frame[~gated].groupby("agent")["high_effort"].mean()
    if not mix.index.isin(ungated_rates.index).all():
        raise ValueError("An agent with gated PRs has no ungated PRs")
    return float(frame.loc[gated, "high_effort"].mean()), float((mix * ungated_rates.reindex(mix.index)).sum())


def agent_only_predictions(frame: pd.DataFrame) -> np.ndarray:
    """Out-of-fold scores from agent identity alone: the Agent-only model of decomposition_models.csv."""
    y = frame["high_effort"].astype(int).to_numpy()
    agents = frame[["agent"]]
    predictions = np.full(len(frame), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, test in cv.split(agents, y, frame["repo_id"].to_numpy()):
        pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")),
                             ("model", LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED))])
        pipeline.fit(agents.iloc[train], y[train])
        predictions[test] = pipeline.predict_proba(agents.iloc[test])[:, 1]
    return predictions


def refit(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fold assignment and out-of-fold scores of the full, context-only and agent-only models on this frame."""
    folds = np.full(len(frame), -1)
    scores = {FULL: out_of_fold_predictions(frame, REVIEWABILITY_FEATURES, "high_effort", fold_out=folds),
              CONTEXT: out_of_fold_predictions(frame, [], "high_effort"),
              AGENT: agent_only_predictions(frame)}
    return scores, folds


def stored(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The primary out-of-fold scores and folds of the rows still in the frame."""
    return {name: frame[column].to_numpy() for name, column in STORED.items()}, frame["cv_fold"].to_numpy()


def row(variant: str, protocol: str, metric: str, value: float, n_prs: int, n_repos: int,
        ci_low: float = np.nan, ci_high: float = np.nan) -> dict:
    return {"variant": variant, "protocol": protocol, "metric": metric, "value": float(value),
            "ci_low": float(ci_low), "ci_high": float(ci_high), "n_prs": int(n_prs), "n_repos": int(n_repos)}


def evaluate(frame: pd.DataFrame, scores: dict[str, np.ndarray], folds: np.ndarray, variant: str, protocol: str,
             replicates: int) -> list[dict]:
    """Every model and queue metric for one set of rows and scores."""
    y = frame["high_effort"].astype(int)
    n_repos = frame["repo_id"].nunique()
    rows = []

    def add(metric, value, ci_low=np.nan, ci_high=np.nan, over=frame):
        rows.append(row(variant, protocol, metric, value, len(over), over["repo_id"].nunique(), ci_low, ci_high))

    add("high_effort_rate", y.mean())
    for name, score in scores.items():
        add(f"auc_{name}", roc_auc_score(y, score))
    boot = clustered_bootstrap_difference(frame, scores[FULL], scores[CONTEXT], "high_effort", replicates)
    add("auc_diff_full_minus_context", boot["difference"], boot["ci_low"], boot["ci_high"])

    codex = (frame["agent"] == CODEX).to_numpy()
    for name in (FULL, CONTEXT):
        scored = frame.assign(score=scores[name], cv_fold=folds)
        table = grouped_auc(scored, "score", "repo_id", "high_effort", min_group=10)
        eligible = frame[frame["repo_id"].isin(table["repo_id"])]
        add(f"within_repo_mean_auc_{name}", table["roc_auc"].mean(), over=eligible)
        add(f"within_repo_median_auc_{name}", table["roc_auc"].median(), over=eligible)
        within_codex = same_fold_grouped_auc(scored[codex], "score", "agent", "high_effort", min_group=50)
        add(f"within_codex_auc_{name}", within_codex["roc_auc"].iloc[0], over=frame[codex])

    resamples = repository_resamples(n_repos, replicates)
    load = matched_load(frame, scores[FULL], resamples)
    if not np.isclose(load["local"], coverage_at(frame.assign(score=scores[FULL]), "score", CAPACITY, per_repo=True)):
        raise RuntimeError(f"{variant}: local coverage differs from revision_addenda.coverage_at")
    add("matched_load_share", load["load_share"])
    add("coverage_global_matched_load", load["global"])
    add("coverage_local", load["local"])
    add("coverage_random_quota_matched", load["random"])
    add("coverage_local_minus_random", load["local"] - load["random"], load["gain_ci_low"], load["gain_ci_high"])
    # The same two queues, counting one kind of feedback event at a time.
    for label, column in EVENT_TYPES.items():
        by_type = matched_load(frame, scores[FULL], resamples, column)
        for queue in ("global", "local", "random"):
            add(f"coverage_{label}_{queue}", by_type[queue])
    for queue, enrichment in (("local", local_enrichment), ("global", global_enrichment)):
        for name in GATE_NAMES:
            result = enrichment(frame, scores[FULL], GATES[name], resamples)
            add(f"enrichment_{queue}_{name}", result["enrichment"], result["ci_low"], result["ci_high"])
            add(f"missed_{queue}_{name}", result["missed"])
    return rows


def dominant_facts(m: pd.DataFrame, dominant) -> list[dict]:
    """Counts for the dominant repository, and its context-only scores in the fold that held it out."""
    variant = "dominant_repository"
    inside = m["repo_id"] == dominant
    own = m[inside]
    flagged = m[m["test_deletion_flag"].astype(bool)]
    codex_flagged = flagged[flagged["agent"] == CODEX]
    if own["cv_fold"].nunique() != 1 or own["language"].nunique() != 1:
        raise RuntimeError("The dominant repository does not have one held-out fold and one language")
    fold, language = own["cv_fold"].iloc[0], own["language"].iloc[0]
    training = m[(m["cv_fold"] != fold) & (m["language"] == language)]
    other_codex = m[(m["cv_fold"] == fold) & (m["agent"] == CODEX) & ~inside]
    context = STORED[CONTEXT]

    def fact(metric, value, over, protocol="descriptive"):
        return row(variant, protocol, metric, value, len(over), over["repo_id"].nunique())

    return [
        fact("prs", len(own), own),
        fact("share_of_cohort", len(own) / len(m), m),
        fact("codex_prs", (own["agent"] == CODEX).sum(), own),
        fact("feedback_events", own["feedback_events"].sum(), own),
        fact("high_effort_prs", own["high_effort"].sum(), own),
        fact("test_deletion_prs", own["test_deletion_flag"].astype(bool).sum(), own),
        fact("test_deletion_prs_cohort", len(flagged), m),
        fact("test_deletion_prs_codex", len(codex_flagged), m[m["agent"] == CODEX]),
        fact("test_deletion_prs_codex_dominant", (codex_flagged["repo_id"] == dominant).sum(), own),
        # Grouped folds keep the repository out of its own training set, so these are other repositories' PRs.
        fact("same_language_training_high_effort_rate", training["high_effort"].mean(), training),
        fact("held_out_fold_mean_context_score", own[context].mean(), own, "stored"),
        fact("held_out_fold_mean_context_score_other_codex", other_codex[context].mean(), other_codex, "stored"),
    ]


def leave_one_out_rows(m: pd.DataFrame, score: np.ndarray, dominant) -> list[dict]:
    """Range of the local enrichment over the removals of every repository except the dominant one."""
    sizes = m.groupby("repo_id").size()
    rows = []
    for name in GATE_NAMES:
        others = leave_one_out_enrichment(m, score, GATES[name]).drop(dominant)
        for label, removed in (("min", others.idxmin()), ("max", others.idxmax())):
            rows.append(row("leave_one_out_other", "stored", f"enrichment_local_{name}_{label}", others[removed],
                            len(m) - sizes[removed], len(sizes) - 1))
    rows.append(row("leave_one_out_other", "stored", "repositories_removed_in_turn", len(others), len(m), len(sizes)))
    return rows


def ever_gated_rows(m: pd.DataFrame, table_dir: Path) -> list[dict]:
    """PRs gated at the opening checkpoint and at any checkpoint, as shares of the cohort."""
    emergence = pd.read_csv(table_dir / "gate_emergence.csv")
    record = emergence[(emergence["gate"] == "hard_gate") & (emergence["history_filter"] == "merge_excluded")]
    if len(record) != 1 or int(record["gated_at_checkpoint"].iloc[0]) != int(m["hard_gate"].astype(bool).sum()):
        raise RuntimeError("gate_emergence.csv does not describe this analysis matrix")
    rows = []
    for label, column in (("opening", "gated_at_checkpoint"), ("ever", "ever_gated")):
        count = int(record[column].iloc[0])
        rows.append(row("primary", "descriptive", f"gated_prs_{label}", count, len(m), m["repo_id"].nunique()))
        rows.append(row("primary", "descriptive", f"gated_share_{label}", count / len(m), len(m), m["repo_id"].nunique()))
    return rows


def gated_mix_rows(m: pd.DataFrame, table_dir: Path) -> list[dict]:
    """The two rates behind the agent-adjusted any-of-five contrast; they must reproduce the published difference."""
    gated, ungated = gated_mix_rates(m, GATES["any_of_five"])
    published = pd.read_csv(table_dir / "gate_stratified.csv").set_index(["gate", "scope"])
    published = published.loc["any_of_five", "adjusted_diff"].dropna()
    if len(published) != 1 or not np.isclose(gated - ungated, published.iloc[0], rtol=1e-9, atol=1e-12):
        raise RuntimeError("the gated-mix rates do not reproduce the adjusted difference in gate_stratified.csv")
    return [row("primary", "descriptive", f"high_effort_rate_{label}_gated_agent_mix", value, len(m), m["repo_id"].nunique())
            for label, value in (("gated", gated), ("ungated", ungated))]


def check_against_tables(rows: list[dict], agent_only_auc: float, table_dir: Path, replicates: int) -> int:
    """Require the full-cohort values to equal the tables already behind the paper."""
    got = {r["metric"]: r for r in rows}

    def table(name, index):
        return pd.read_csv(table_dir / name).set_index(index)

    models = {FULL: "Learned reviewability model", CONTEXT: "Context-only model"}
    performance = table("decomposition_models.csv", "model")
    within_repo = table("within_repo_auc_summary.csv", "model")
    within_agent = table("within_agent_auc.csv", ["model", "agent"])
    policy = table("local_policy_sensitivity.csv", "policy").loc[models[FULL]]
    matched = table("local_matched_random.csv", ["variant", "policy"]).loc[("floor_20pct", models[FULL])]
    increment = table("auc_increment_bootstrap.csv", "comparison").loc["full_minus_context"]
    gates = table("gate_enrichment.csv", ["queue", "gate"])
    pairs = [
        ("agent-only AUC", agent_only_auc, performance.loc["Agent-only", "roc_auc"]),
        ("full minus context", got["auc_diff_full_minus_context"]["value"], increment["difference"]),
        ("load share", got["matched_load_share"]["value"], matched["load_share"]),
        ("global coverage", got["coverage_global_matched_load"]["value"], policy["global_coverage_matched_load"]),
        ("local coverage", got["coverage_local"]["value"], policy["local_coverage"]),
        ("random coverage", got["coverage_random_quota_matched"]["value"], matched["matched_random_coverage"]),
    ]
    intervals = [
        ("full minus context", got["auc_diff_full_minus_context"], increment["ci_low"], increment["ci_high"]),
        ("local gain", got["coverage_local_minus_random"], matched["diff_ci_low_pp"] / 100,
         matched["diff_ci_high_pp"] / 100),
    ]
    for name, model in models.items():
        pairs.append((f"within-repo median {name}", got[f"within_repo_median_auc_{name}"]["value"],
                      within_repo.loc[model, "median"]))
        pairs.append((f"within-Codex {name}", got[f"within_codex_auc_{name}"]["value"],
                      within_agent.loc[(model, CODEX), "roc_auc"]))
    for queue, label in (("local", "per_repo"), ("global", "global")):
        for gate in GATE_NAMES:
            reference = gates.loc[(label, gate)]
            result = got[f"enrichment_{queue}_{gate}"]
            pairs.append((f"{queue} enrichment {gate}", result["value"], reference["enrichment"]))
            pairs.append((f"{queue} missed {gate}", got[f"missed_{queue}_{gate}"]["value"], reference["observed_miss"]))
            intervals.append((f"{queue} enrichment {gate}", result, reference["enrichment_ci_low"],
                              reference["enrichment_ci_high"]))
    # The tables hold 2,000-replicate intervals; a run with another count can only match the point values.
    if replicates == B:
        for label, result, low, high in intervals:
            pairs += [(f"{label} CI low", result["ci_low"], low), (f"{label} CI high", result["ci_high"], high)]
    for label, new, old in pairs:
        if not np.isclose(new, old, rtol=1e-9, atol=1e-12):
            raise RuntimeError(f"full-cohort {label} is {new}, but the existing table has {old}")
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-repository and Copilot sensitivity analysis.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"),
                        help="accepted for a uniform command line; this script reads no raw data")
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    parser.add_argument("--bootstrap-replicates", type=int, default=B)
    args = parser.parse_args()
    table_dir = args.output_dir / "tables"
    if not (table_dir / "gate_enrichment.csv").exists():
        raise FileNotFoundError(f"{table_dir / 'gate_enrichment.csv'} not found; run run_analysis_v2.py, "
                                "robustness_addenda.py and revision_addenda.py first")

    m = pd.read_parquet(args.output_dir / "analysis_matrix.parquet").reset_index(drop=True)
    missing = set(list(STORED.values()) + REVIEWABILITY_FEATURES + CATEGORICAL_CONTROLS + list(GATES.values())
                  + ["repo_id", "high_effort", "feedback_events", "total_changes", "cv_fold"]
                  + list(EVENT_TYPES.values())) - set(m.columns)
    if missing:
        raise ValueError(f"analysis_matrix.parquet lacks {sorted(missing)}")
    replicates = args.bootstrap_replicates

    # A full-cohort refit must reproduce the stored scores, or stored and refit variants are not comparable.
    primary_scores, primary_folds = stored(m)
    full_refit, full_folds = refit(m)
    if not np.array_equal(full_folds, primary_folds):
        raise RuntimeError("the full-cohort refit does not reproduce cv_fold")
    for name, score in primary_scores.items():
        if not np.array_equal(full_refit[name], score):
            raise RuntimeError(f"the full-cohort refit of the {name} model does not reproduce the stored scores")
    primary = evaluate(m, primary_scores, primary_folds, "primary", "stored", replicates)
    agent_only_auc = roc_auc_score(m["high_effort"], full_refit[AGENT])
    checked = check_against_tables(primary, agent_only_auc, table_dir, replicates)
    print(f"primary done; refit exact, {checked} values equal the existing tables", flush=True)

    dominant = dominant_repository(m)
    is_dominant, is_copilot = m["repo_id"] == dominant, m["agent"] == COPILOT
    rows = primary + ever_gated_rows(m, table_dir) + gated_mix_rows(m, table_dir) + dominant_facts(m, dominant)
    rows += leave_one_out_rows(m, primary_scores[FULL], dominant)
    for variant, keep, protocols in (
        ("without_dominant", ~is_dominant, (("stored", stored), ("refit", refit))),
        ("without_copilot", ~is_copilot, (("stored", stored),)),
        ("without_copilot_and_dominant", ~is_copilot & ~is_dominant, (("stored", stored),)),
    ):
        frame = m[keep].reset_index(drop=True)
        for protocol, scorer in protocols:
            scores, folds = scorer(frame)
            rows += evaluate(frame, scores, folds, variant, protocol, replicates)
            print(f"{variant} ({protocol}) done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(table_dir / "repository_sensitivity.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
