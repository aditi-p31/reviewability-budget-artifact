from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from reviewability.features import aggregate_change_features


SEED = 42
SNAPSHOT_REVISION = "4c65121fd48b495017d725014fe0e4cdb4b599e5"
EXPECTED_SHA256 = {
    "pr_comments.parquet": "b8d16135cdd33de13aae32d50523b2b77b508412b245f80f1e3664c9b8b7dacd",
    "pr_commit_details.parquet": "28efcc5b23c657fad8aa3da374fad40d164934e5aeefc5e23ad55ec69a592836",
    "pr_commits.parquet": "339228e250d420cd20ffe4b90583d57040263427ea605c1c039631b8ca2bfb4f",
    "pr_review_comments_v2.parquet": "a0739f9c808fa1c720037e162efa27baadeedb7180ea94a22dad5062adc71be8",
    "pr_reviews.parquet": "3b7996c6365000e9e7f91bb428ecff78b36290997bee4732e840b0f5cdce70f5",
    "pr_task_type.parquet": "f32a97a45ac944f4ea473327e62d8f41361502c2b6b3778e76fb64c2b8896476",
    "pr_timeline.parquet": "9f45c52c0a7ffa4395ea6c7ce5beb993b3dfb2425ef3848c6d28e2e96471a6f8",
    "pull_request.parquet": "08f520b5ef36b6281f82090db09ac14aefc3534ee113886e7bc85131fd8d214c",
    "repository.parquet": "5b76717c39be1cada097d680aa0fcecd03611aa52ae05ef7f1d1e0e1e8b34192",
}

SIZE_FEATURES = ["log_total_changes", "log_file_count"]
TOPOLOGY_FEATURES = SIZE_FEATURES + [
    "module_count",
    "dispersion_entropy",
    "max_module_share",
    "max_file_share",
    "extension_count",
    "mean_path_depth",
    "max_path_depth",
    "new_file_fraction",
    "deleted_file_fraction",
]
REVIEWABILITY_FEATURES = TOPOLOGY_FEATURES + [
    "test_change_ratio",
    "doc_change_ratio",
    "source_change_ratio",
    "generated_file_fraction",
    "touches_tests",
    "touches_docs",
    "touches_ci",
    "touches_dependencies",
    "touches_config",
    "touches_migration",
    "touches_auth",
    "touches_api",
    "code_without_test",
    "test_deletion_flag",
    "critical_area_count",
]
CATEGORICAL_CONTROLS = ["agent", "language"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reviewability-budget empirical study.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-hash-check", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_data(data_dir: Path) -> pd.DataFrame:
    rows = []
    for filename, expected in EXPECTED_SHA256.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256(path)
        rows.append({"file": filename, "sha256": actual, "verified": actual == expected})
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {filename}: {actual}")
    return pd.DataFrame(rows)


def attach_human_feedback(prs: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    authors = prs[["id", "user"]].rename(columns={"id": "pr_id", "user": "author"})

    comments = pd.read_parquet(
        data_dir / "pr_comments.parquet", columns=["pr_id", "user", "user_type"]
    ).merge(authors, on="pr_id", how="left")
    comments = comments[(comments["user_type"] == "User") & (comments["user"] != comments["author"])]
    comment_counts = comments.groupby("pr_id").size().rename("human_issue_comments")

    reviews = pd.read_parquet(
        data_dir / "pr_reviews.parquet", columns=["id", "pr_id", "user", "user_type", "state"]
    ).merge(authors, on="pr_id", how="left")
    reviews = reviews[(reviews["user_type"] == "User") & (reviews["user"] != reviews["author"])]
    review_counts = reviews.groupby("pr_id").size().rename("human_reviews")
    change_request_counts = (
        reviews[reviews["state"] == "CHANGES_REQUESTED"].groupby("pr_id").size().rename("change_requests")
    )

    inline = pd.read_parquet(
        data_dir / "pr_review_comments_v2.parquet", columns=["pull_request_review_id"]
    ).merge(reviews[["id", "pr_id"]], left_on="pull_request_review_id", right_on="id", how="inner")
    inline_counts = inline.groupby("pr_id").size().rename("human_inline_comments")

    out = prs.join(comment_counts, on="id").join(review_counts, on="id")
    out = out.join(change_request_counts, on="id").join(inline_counts, on="id")
    count_columns = ["human_issue_comments", "human_reviews", "change_requests", "human_inline_comments"]
    out[count_columns] = out[count_columns].fillna(0).astype(int)
    out["feedback_events"] = out[
        ["human_issue_comments", "human_reviews", "human_inline_comments"]
    ].sum(axis=1)
    out["any_feedback"] = (out["feedback_events"] > 0).astype(int)
    out["any_formal_review"] = (out["human_reviews"] > 0).astype(int)
    out["high_effort"] = (out["feedback_events"] >= 2).astype(int)
    return out


def load_cohort(data_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    prs = pd.read_parquet(data_dir / "pull_request.parquet")
    prs["created_at"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    prs["closed_at"] = pd.to_datetime(prs["closed_at"], utc=True, errors="coerce")
    prs["merged_at"] = pd.to_datetime(prs["merged_at"], utc=True, errors="coerce")
    prs["instant_merge"] = prs["merged_at"].notna() & (
        (prs["merged_at"] - prs["created_at"]).dt.total_seconds() < 60
    )

    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha"])
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()
    commit_counts = commits.groupby("pr_id").size().rename("commit_count")
    first_commits = commits[commits["commit_order"] == 0][["pr_id", "sha"]]
    prs = prs.join(commit_counts, on="id")
    prs = attach_human_feedback(prs, data_dir)

    repositories = pd.read_parquet(
        data_dir / "repository.parquet", columns=["id", "language", "stars", "forks"]
    ).rename(columns={"id": "repo_id"})
    prs = prs.merge(repositories, on="repo_id", how="left")
    prs["language"] = prs["language"].fillna("Unknown")

    details = pd.read_parquet(
        data_dir / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "status", "additions", "deletions"],
    )
    opening_details = details.merge(first_commits, on=["pr_id", "sha"], how="inner")
    opening_features = aggregate_change_features(opening_details)
    cohort = prs.merge(opening_features, left_on="id", right_on="pr_id", how="inner")

    flow = {
        "all_agent_prs": int(len(prs)),
        "closed_prs": int((prs["state"] == "closed").sum()),
        "instant_merges": int(prs["instant_merge"].sum()),
        "with_first_commit_features": int(len(cohort)),
    }
    cohort = cohort[(cohort["state"] == "closed") & ~cohort["instant_merge"]].copy()
    flow["analysis_cohort_closed_noninstant"] = int(len(cohort))
    flow["single_commit_sensitivity_cohort"] = int((cohort["commit_count"] == 1).sum())
    flow["high_effort_prs"] = int(cohort["high_effort"].sum())
    flow["prs_with_any_feedback"] = int(cohort["any_feedback"].sum())
    return cohort.reset_index(drop=True), flow


def make_pipeline(numeric_features: list[str]) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [("numeric", numeric, numeric_features), ("categorical", categorical, CATEGORICAL_CONTROLS)]
    )
    model = LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def out_of_fold_predictions(
    frame: pd.DataFrame, numeric_features: list[str], target: str, splits: int = 5
) -> np.ndarray:
    y = frame[target].astype(int).to_numpy()
    groups = frame["repo_id"].to_numpy()
    features = frame[numeric_features + CATEGORICAL_CONTROLS]
    predictions = np.full(len(frame), np.nan)
    cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    for train, test in cv.split(features, y, groups):
        pipeline = make_pipeline(numeric_features)
        pipeline.fit(features.iloc[train], y[train])
        predictions[test] = pipeline.predict_proba(features.iloc[test])[:, 1]
    if np.isnan(predictions).any():
        raise RuntimeError("Out-of-fold prediction vector is incomplete")
    return predictions


def model_metrics(y: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, predictions)),
        "average_precision": float(average_precision_score(y, predictions)),
        "brier_score": float(brier_score_loss(y, predictions)),
    }


def policy_metrics(
    frame: pd.DataFrame, score: np.ndarray | pd.Series, label: str, policy: str
) -> list[dict[str, float | str | int]]:
    ranked = frame[[label, "feedback_events", "total_changes"]].copy()
    ranked["score"] = np.asarray(score)
    ranked = ranked.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
    positives = ranked[label].sum()
    total_effort = ranked["feedback_events"].sum()
    rows = []
    for capacity in (0.05, 0.10, 0.20, 0.30):
        flagged_count = max(1, int(np.floor(len(ranked) * capacity)))
        flagged = ranked.head(flagged_count)
        true_positive = flagged[label].sum()
        rows.append(
            {
                "policy": policy,
                "capacity_pct": int(capacity * 100),
                "flagged_prs": flagged_count,
                "precision": float(true_positive / flagged_count),
                "recall": float(true_positive / positives) if positives else np.nan,
                "feedback_coverage": float(flagged["feedback_events"].sum() / total_effort)
                if total_effort
                else np.nan,
            }
        )
    return rows


def clustered_bootstrap_difference(
    frame: pd.DataFrame,
    score_a: np.ndarray,
    score_b: np.ndarray,
    target: str,
    replicates: int = 500,
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    groups = frame["repo_id"].to_numpy()
    unique_groups = np.unique(groups)
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    y = frame[target].to_numpy()
    differences = []
    for _ in range(replicates):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sample = np.concatenate([indices[group] for group in sampled_groups])
        if np.unique(y[sample]).size < 2:
            continue
        differences.append(
            roc_auc_score(y[sample], score_a[sample]) - roc_auc_score(y[sample], score_b[sample])
        )
    values = np.asarray(differences)
    return {
        "difference": float(roc_auc_score(y, score_a) - roc_auc_score(y, score_b)),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_replicates": int(len(values)),
    }


def fit_coefficient_table(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    pipeline = make_pipeline(REVIEWABILITY_FEATURES)
    columns = REVIEWABILITY_FEATURES + CATEGORICAL_CONTROLS
    pipeline.fit(frame[columns], frame[target])
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["model"].coef_[0]
    return (
        pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
        .assign(abs_coefficient=lambda d: d["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .drop(columns="abs_coefficient")
    )


def budget_gradient(frame: pd.DataFrame) -> pd.DataFrame:
    bins = [-np.inf, 3, 6, 9, 12, np.inf]
    labels = ["0-3", "4-6", "7-9", "10-12", "13+"]
    work = frame.copy()
    work["budget_band"] = pd.cut(work["reviewability_points"], bins=bins, labels=labels)
    return (
        work.groupby("budget_band", observed=True)
        .agg(
            prs=("id", "size"),
            high_effort_rate=("high_effort", "mean"),
            any_feedback_rate=("any_feedback", "mean"),
            mean_feedback_events=("feedback_events", "mean"),
            hard_gate_rate=("hard_gate", "mean"),
        )
        .reset_index()
    )


def make_figures(policy: pd.DataFrame, gradient: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    palette = {"Reviewability points": "#0072B2", "Learned reviewability model": "#009E73", "Size-only model": "#D55E00"}

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for policy_name, group in policy.groupby("policy"):
        ax.plot(
            group["capacity_pct"],
            group["feedback_coverage"] * 100,
            marker="o",
            linewidth=2.5,
            label=policy_name,
            color=palette.get(policy_name),
        )
    ax.plot([5, 10, 20, 30], [5, 10, 20, 30], linestyle="--", color="#777777", label="Random allocation")
    ax.set(xlabel="PRs escalated (%)", ylabel="Observed human-feedback events covered (%)")
    ax.set_xlim(4, 31)
    ax.set_ylim(0, 100)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "policy_utility.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sns.barplot(data=gradient, x="budget_band", y="any_feedback_rate", color="#0072B2", ax=axes[0])
    sns.barplot(data=gradient, x="budget_band", y="mean_feedback_events", color="#009E73", ax=axes[1])
    axes[0].set(xlabel="Reviewability-points band", ylabel="PRs with human feedback")
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes[1].set(xlabel="Reviewability-points band", ylabel="Mean human-feedback events")
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "budget_gradient.png", dpi=220)
    plt.close(fig)


def run() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    manifest = None if args.skip_hash_check else verify_data(args.data_dir)
    if manifest is not None:
        manifest.to_csv(table_dir / "data_manifest.csv", index=False)

    cohort, flow = load_cohort(args.data_dir)

    feature_sets = {
        "Size-only model": SIZE_FEATURES,
        "Size + topology model": TOPOLOGY_FEATURES,
        "Learned reviewability model": REVIEWABILITY_FEATURES,
    }
    predictions = {}
    metrics_rows = []
    for model_name, feature_list in feature_sets.items():
        prediction = out_of_fold_predictions(cohort, feature_list, "high_effort")
        predictions[model_name] = prediction
        metrics_rows.append({"model": model_name, **model_metrics(cohort["high_effort"], prediction)})
    model_table = pd.DataFrame(metrics_rows)
    model_table.to_csv(table_dir / "model_performance.csv", index=False)

    artifact_columns = list(
        dict.fromkeys(
            [
                "id",
                "repo_id",
                "agent",
                "language",
                "commit_count",
                "human_issue_comments",
                "human_reviews",
                "human_inline_comments",
                "feedback_events",
                "any_feedback",
                "any_formal_review",
                "high_effort",
                "reviewability_points",
                "hard_gate",
            ]
            + REVIEWABILITY_FEATURES
        )
    )
    analysis_matrix = cohort[artifact_columns].copy()
    for model_name, prediction in predictions.items():
        column_name = model_name.lower().replace(" ", "_").replace("+", "plus")
        analysis_matrix[f"oof_{column_name}"] = prediction
    analysis_matrix.to_parquet(output_dir / "analysis_matrix.parquet", index=False)

    policies = []
    policies.extend(
        policy_metrics(cohort, cohort["reviewability_points"], "high_effort", "Reviewability points")
    )
    policies.extend(
        policy_metrics(cohort, predictions["Size-only model"], "high_effort", "Size-only model")
    )
    policies.extend(
        policy_metrics(
            cohort,
            predictions["Learned reviewability model"],
            "high_effort",
            "Learned reviewability model",
        )
    )
    policy_table = pd.DataFrame(policies)
    policy_table.to_csv(table_dir / "policy_simulation.csv", index=False)

    bootstrap = clustered_bootstrap_difference(
        cohort,
        predictions["Learned reviewability model"],
        predictions["Size-only model"],
        "high_effort",
    )
    pd.DataFrame([bootstrap]).to_csv(table_dir / "auc_increment_bootstrap.csv", index=False)

    robustness_rows = []
    for cohort_name, subset in {
        "all_closed_noninstant": cohort,
        "single_commit_closed_noninstant": cohort[cohort["commit_count"] == 1].copy(),
    }.items():
        for target in ["any_feedback", "any_formal_review"]:
            for model_name, feature_list in {
                "Size-only model": SIZE_FEATURES,
                "Learned reviewability model": REVIEWABILITY_FEATURES,
            }.items():
                prediction = out_of_fold_predictions(subset, feature_list, target)
                robustness_rows.append(
                    {
                        "cohort": cohort_name,
                        "target": target,
                        "model": model_name,
                        "n": len(subset),
                        "positive_rate": subset[target].mean(),
                        **model_metrics(subset[target], prediction),
                    }
                )
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(table_dir / "robustness_checks.csv", index=False)

    coefficients = fit_coefficient_table(cohort, "high_effort")
    coefficients.to_csv(table_dir / "full_model_coefficients.csv", index=False)
    gradient = budget_gradient(cohort)
    gradient.to_csv(table_dir / "budget_gradient.csv", index=False)
    make_figures(policy_table, gradient, figure_dir)

    hard_gate_summary = {
        "flagged_prs": int(cohort["hard_gate"].sum()),
        "flag_rate": float(cohort["hard_gate"].mean()),
        "high_effort_rate_flagged": float(cohort.loc[cohort["hard_gate"] == 1, "high_effort"].mean()),
        "high_effort_rate_not_flagged": float(cohort.loc[cohort["hard_gate"] == 0, "high_effort"].mean()),
    }
    summary = {
        "dataset": {
            "name": "AIDev",
            "revision": SNAPSHOT_REVISION,
            "license": "CC BY 4.0",
        },
        "cohort_flow": flow,
        "primary_outcome": {
            "definition": "at least two observed human feedback events",
            "positive_rate": float(cohort["high_effort"].mean()),
        },
        "models": model_table.set_index("model").to_dict(orient="index"),
        "auc_increment_reviewability_over_size": bootstrap,
        "hard_gate": hard_gate_summary,
        "limitations": [
            "AIDev does not provide commit timestamps, so the first listed commit is an opening-snapshot proxy rather than a reconstructed PR-opening diff.",
            "User-type metadata can misclassify service accounts; outcomes exclude Bot accounts and the PR author but may retain automation labeled as User.",
            "The retrospective policy simulation estimates triage utility, not the causal effect of enforcing a budget.",
            "Repository-grouped cross-validation tests transfer to held-out repositories but does not establish production impact.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
