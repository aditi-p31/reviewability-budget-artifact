"""Revised reviewability-budget analysis (v2).

Changes from run_analysis.py (v1), each addressing a validity issue found in review:

1. Opening snapshot = first NON-EMPTY listed commit. In v1 the first listed commit was
   used; 96.8% of Copilot PRs open with a zero-line "Initial plan" commit, so v1
   features described an empty diff for the dominant positive subpopulation.
2. Context-only baseline (agent + repository language, no diff features) quantifies
   how much discrimination comes from context rather than change signals.
3. Within-repository and within-agent out-of-fold evaluation, plus a per-repository
   escalation queue in the policy simulation (the deployment-relevant setting).
4. Hard gate implemented as five independent triggers as described in the manuscript;
   the v1 compound gate is retained for comparison, with per-agent breakdowns.
5. Static-points tie-break sensitivity; 2,000-replicate cluster bootstrap; cohort
   repository counts recorded.
"""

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

from reviewability.features import aggregate_change_features, path_attributes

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

MODEL_FEATURES: dict[str, list[str]] = {
    "Context-only model": [],
    "Size-only model": SIZE_FEATURES,
    "Size + topology model": TOPOLOGY_FEATURES,
    "Learned reviewability model": REVIEWABILITY_FEATURES,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the revised reviewability-budget study.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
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


def select_opening_commits(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (opening_details, opening_meta) using the first NON-EMPTY listed commit.

    opening_meta has one row per PR with the chosen sha, its listed order, and
    whether any non-empty commit existed at all.
    """
    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha"])
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()

    details = pd.read_parquet(
        data_dir / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "status", "additions", "deletions"],
    )
    additions = pd.to_numeric(details["additions"], errors="coerce").fillna(0).clip(lower=0)
    deletions = pd.to_numeric(details["deletions"], errors="coerce").fillna(0).clip(lower=0)
    details = details.assign(line_changes=additions + deletions)

    commit_totals = (
        details.groupby(["pr_id", "sha"], sort=False)["line_changes"].sum().rename("commit_line_changes")
    )
    ordered = commits.merge(commit_totals, on=["pr_id", "sha"], how="inner")
    nonempty = ordered[ordered["commit_line_changes"] > 0]
    first_nonempty = (
        nonempty.sort_values("commit_order").drop_duplicates("pr_id", keep="first")[
            ["pr_id", "sha", "commit_order"]
        ]
    ).rename(columns={"commit_order": "opening_commit_order"})

    opening_details = details.merge(first_nonempty[["pr_id", "sha"]], on=["pr_id", "sha"], how="inner")
    return opening_details, first_nonempty



def snapshot_ordering(data_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    """Establish that the opening snapshot precedes the first human feedback event.

    AIDev carries no commit timestamps, but pr_timeline preserves GitHub's event
    order. Each PR's opening commit is located by its sha among the ``committed``
    events. Human feedback is located three ways: ``commented`` rows carry an
    actor and are compared by row; ``reviewed`` rows carry no actor, so they are
    attributed positionally to pr_reviews (both chronological within a PR) where
    the per-PR counts agree; comments and reviews present in the source tables
    but absent from the timeline have no row and are bracketed by timestamp
    against the timestamped events on either side of the opening commit row.
    A PR is ``feedback_first`` when attributable human non-author feedback is
    at or before the commit row (or timestamped at or before the last stamped
    event preceding it); ``review_unverifiable`` when an unattributable review
    row, or a source-only feedback timestamp inside the unstamped bracket, could
    precede the snapshot; ``snapshot_precedes_feedback`` otherwise. Returns one
    row per cohort PR; ``attrs["ordering_stats"]`` holds the event counts.
    """
    tl = pd.read_parquet(data_dir / "pr_timeline.parquet").reset_index().rename(columns={"index": "row"})
    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha"]).drop_duplicates()
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()
    opening = cohort[["id", "opening_commit_order"]].merge(
        commits, left_on=["id", "opening_commit_order"], right_on=["pr_id", "commit_order"], how="left"
    )[["id", "sha"]]
    committed = tl[tl["event"] == "committed"][["pr_id", "commit_id", "row"]]
    opening = opening.merge(committed, left_on=["id", "sha"], right_on=["pr_id", "commit_id"], how="left")
    opening = opening.groupby("id", as_index=False)["row"].min().rename(columns={"row": "commit_row"})
    # Diagnostic for the ordering rule's error direction: a ``reviewed`` event
    # that cites a commit before that commit's first ``committed`` listing means
    # the timeline lists the commit later than its content was visible (as after
    # a force-push or a duplicated block of events). A later listing can only
    # place the opening snapshot later, that is, toward exclusion.
    cited = tl[tl["event"] == "reviewed"][["pr_id", "commit_id", "row"]]
    first_listing = committed.groupby(["pr_id", "commit_id"], as_index=False)["row"].min().rename(columns={"row": "first_listed_row"})
    early_cite = cited.merge(first_listing, on=["pr_id", "commit_id"])
    early_cite = early_cite[early_cite["row"] < early_cite["first_listed_row"]]
    early_cite = early_cite.merge(opening, left_on="pr_id", right_on="id", how="left")
    early_cite_prs = set(early_cite["pr_id"])
    early_cite_opening_prs = set(early_cite.loc[early_cite["first_listed_row"] == early_cite["commit_row"], "pr_id"])

    authors = pd.read_parquet(data_dir / "pull_request.parquet", columns=["id", "user"]).rename(columns={"user": "pr_author"})
    comments = pd.read_parquet(data_dir / "pr_comments.parquet", columns=["user", "user_type"])
    humans_c = set(comments.loc[comments["user_type"] == "User", "user"])
    # Comments: timeline ``commented`` rows carry the actor.
    fb_c = tl[tl["event"] == "commented"].merge(authors, left_on="pr_id", right_on="id", how="left")
    fb_c = fb_c[(fb_c["actor"] != fb_c["pr_author"]) & fb_c["actor"].isin(humans_c)][["pr_id", "row"]]
    # Reviews: timeline ``reviewed`` rows carry no actor. Attribute them to pr_reviews
    # positionally (both chronological within a PR) where the per-PR counts agree;
    # where they disagree, any review row before the snapshot makes ordering unverifiable.
    rv = tl[tl["event"] == "reviewed"][["pr_id", "row"]].sort_values(["pr_id", "row"]).copy()
    rv["k"] = rv.groupby("pr_id").cumcount()
    ps = pd.read_parquet(data_dir / "pr_reviews.parquet", columns=["pr_id", "user", "user_type", "submitted_at"])
    ps = ps.sort_values(["pr_id", "submitted_at"]).copy(); ps["k"] = ps.groupby("pr_id").cumcount()
    ps = ps.merge(authors, left_on="pr_id", right_on="id", how="left")
    ps["human_nonauthor"] = (ps["user_type"] == "User") & (ps["user"] != ps["pr_author"])
    n_tl = rv.groupby("pr_id").size().rename("n_tl"); n_src = ps.groupby("pr_id").size().rename("n_src")
    cnt = pd.concat([n_tl, n_src], axis=1).fillna(0).astype(int)
    rv = rv.merge(ps[["pr_id", "k", "human_nonauthor"]], on=["pr_id", "k"], how="left").merge(cnt, left_on="pr_id", right_index=True, how="left")
    rv["attributable"] = rv["n_tl"] == rv["n_src"]
    fb_r = rv[rv["attributable"] & rv["human_nonauthor"].fillna(False)][["pr_id", "row"]]
    first_feedback = pd.concat([fb_c, fb_r]).groupby("pr_id")["row"].min().rename("first_feedback_row")
    first_unattrib_review = rv[~rv["attributable"]].groupby("pr_id")["row"].min().rename("first_unattributable_review_row")
    # Source-only feedback: comments and reviews present in pr_comments / pr_reviews
    # but absent from the timeline have no row. Bracket their timestamps against the
    # timestamped timeline events on either side of the opening commit row.
    stamped = tl[["pr_id", "row", "created_at"]].copy()
    stamped["ts"] = pd.to_datetime(stamped["created_at"], utc=True, errors="coerce")
    stamped = stamped[stamped["ts"].notna()].merge(opening[["id", "commit_row"]], left_on="pr_id", right_on="id", how="inner")
    t_before = stamped[stamped["row"] < stamped["commit_row"]].groupby("id")["ts"].max().rename("t_before")
    t_after = stamped[stamped["row"] > stamped["commit_row"]].groupby("id")["ts"].min().rename("t_after")
    pc_all = pd.read_parquet(data_dir / "pr_comments.parquet", columns=["pr_id", "user", "user_type", "created_at"])
    pc_all = pc_all.merge(authors, left_on="pr_id", right_on="id", how="left")
    pc_all["ts"] = pd.to_datetime(pc_all["created_at"], utc=True, errors="coerce")
    n_tl_c = tl[tl["event"] == "commented"].groupby("pr_id").size()
    n_src_c = pc_all.groupby("pr_id").size()
    mis_c = n_src_c[n_src_c > n_tl_c.reindex(n_src_c.index).fillna(0)].index
    mis_r = cnt[cnt["n_src"] > cnt["n_tl"]].index
    pc_h = pc_all[(pc_all["user_type"] == "User") & (pc_all["user"] != pc_all["pr_author"]) & pc_all["pr_id"].isin(mis_c)]
    ps["ts"] = pd.to_datetime(ps["submitted_at"], utc=True, errors="coerce")
    pr_h = ps[ps["human_nonauthor"] & ps["pr_id"].isin(mis_r)]
    t_src = pd.concat([pc_h.groupby("pr_id")["ts"].min(), pr_h.groupby("pr_id")["ts"].min()], axis=1).min(axis=1).rename("t_source_only_feedback")

    out = cohort[["id"]].merge(opening, on="id", how="left")
    out = out.merge(first_feedback, left_on="id", right_index=True, how="left")
    out = out.merge(first_unattrib_review, left_on="id", right_index=True, how="left")
    out = out.merge(t_before, left_on="id", right_index=True, how="left").merge(t_after, left_on="id", right_index=True, how="left")
    out = out.merge(t_src, left_on="id", right_index=True, how="left")
    out["orderable"] = out["commit_row"].notna()
    row_first = out["first_feedback_row"].notna() & (out["commit_row"] >= out["first_feedback_row"])
    src_first = out["t_source_only_feedback"].notna() & out["t_before"].notna() & (out["t_source_only_feedback"] <= out["t_before"])
    out["feedback_first"] = out["orderable"] & (row_first | src_first)
    row_unv = out["first_unattributable_review_row"].notna() & (out["commit_row"] >= out["first_unattributable_review_row"])
    src_after = out["t_after"].notna() & (out["t_source_only_feedback"] >= out["t_after"])
    src_unv = out["t_source_only_feedback"].notna() & ~src_first & ~src_after
    out["review_unverifiable"] = out["orderable"] & ~out["feedback_first"] & (row_unv | src_unv)
    out["snapshot_precedes_feedback"] = out["orderable"] & ~out["feedback_first"] & ~out["review_unverifiable"]
    out["review_cites_commit_before_listing"] = out["id"].isin(early_cite_prs)
    out["review_cites_opening_commit_before_listing"] = out["id"].isin(early_cite_opening_prs)
    out = out[["id", "orderable", "snapshot_precedes_feedback", "feedback_first", "review_unverifiable", "commit_row", "first_feedback_row", "first_unattributable_review_row", "t_source_only_feedback", "review_cites_commit_before_listing", "review_cites_opening_commit_before_listing"]]

    # Ordering statistics: how many timeline events carry a timestamp, and how
    # often consecutive timestamped events within a PR appear out of time order.
    ts = pd.to_datetime(tl["created_at"], utc=True, errors="coerce")
    stamped = tl.assign(ts=ts)[ts.notna()].sort_values("row")
    prev_ts = stamped.groupby("pr_id")["ts"].shift()
    out.attrs["ordering_stats"] = {
        "timeline_events": int(len(tl)),
        "timestamped_events": int(len(stamped)),
        "out_of_order_adjacent_pairs": int((stamped["ts"] < prev_ts).sum()),
        "opening_commit_located": int(out["orderable"].sum()),
        "snapshot_precedes_feedback": int(out["snapshot_precedes_feedback"].sum()),
    }
    return out

def load_cohort(data_dir: Path, ordering_out: Path | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    prs = pd.read_parquet(data_dir / "pull_request.parquet")
    prs["created_at"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    prs["merged_at"] = pd.to_datetime(prs["merged_at"], utc=True, errors="coerce")
    prs["instant_merge"] = prs["merged_at"].notna() & (
        (prs["merged_at"] - prs["created_at"]).dt.total_seconds() < 60
    )

    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha"])
    commit_counts = commits.groupby("pr_id").size().rename("commit_count")
    prs = prs.join(commit_counts, on="id")
    prs = attach_human_feedback(prs, data_dir)

    repositories = pd.read_parquet(
        data_dir / "repository.parquet", columns=["id", "language", "stars", "forks"]
    ).rename(columns={"id": "repo_id"})
    prs = prs.merge(repositories, on="repo_id", how="left")
    prs["language"] = prs["language"].fillna("Unknown")

    opening_details, opening_meta = select_opening_commits(data_dir)
    opening_features = aggregate_change_features(opening_details)
    cohort = prs.merge(opening_features, left_on="id", right_on="pr_id", how="inner")
    cohort = cohort.merge(
        opening_meta[["pr_id", "opening_commit_order"]], left_on="id", right_on="pr_id", how="left"
    )

    closed_noninstant = prs[(prs["state"] == "closed") & ~prs["instant_merge"]]
    flow = {
        "all_agent_prs": int(len(prs)),
        "closed_prs": int((prs["state"] == "closed").sum()),
        "instant_merges": int(prs["instant_merge"].sum()),
        "closed_noninstant": int(len(closed_noninstant)),
        "with_nonempty_commit_features": int(len(cohort)),
    }
    cohort = cohort[(cohort["state"] == "closed") & ~cohort["instant_merge"]].copy()
    flow["closed_noninstant_with_features"] = int(len(cohort))
    flow["excluded_no_nonempty_commit"] = flow["closed_noninstant"] - flow["closed_noninstant_with_features"]

    # Primary cohort requires the opening snapshot to precede any human feedback,
    # so that every feature is checkpoint-visible before the outcome can begin.
    ordering = snapshot_ordering(data_dir, cohort)
    if ordering_out is not None:
        ordering_out.parent.mkdir(parents=True, exist_ok=True)
        ordering.to_csv(ordering_out, index=False)
    for key, value in ordering.attrs["ordering_stats"].items():
        flow[f"ordering_{key}"] = value
    cohort = cohort.merge(ordering[["id", "orderable", "snapshot_precedes_feedback", "feedback_first", "review_unverifiable", "review_cites_commit_before_listing", "review_cites_opening_commit_before_listing"]], on="id", how="left")
    flow["excluded_unorderable"] = int((~cohort["orderable"]).sum())
    flow["excluded_feedback_before_snapshot"] = int(cohort["feedback_first"].sum())
    flow["excluded_review_unverifiable"] = int(cohort["review_unverifiable"].sum())
    cohort = cohort[cohort["snapshot_precedes_feedback"]].copy()
    # Retained PRs in which a review cites a commit before that commit's first
    # listing, and the subset in which that commit is the opening commit.
    flow["retained_review_cites_commit_before_first_listing"] = int(cohort["review_cites_commit_before_listing"].sum())
    flow["retained_review_cites_opening_commit_before_first_listing"] = int(cohort["review_cites_opening_commit_before_listing"].sum())
    cohort = cohort.drop(columns=["review_cites_commit_before_listing", "review_cites_opening_commit_before_listing"])
    flow["analysis_cohort_closed_noninstant"] = int(len(cohort))
    flow["opened_by_later_commit"] = int((cohort["opening_commit_order"] > 0).sum())
    flow["single_commit_sensitivity_cohort"] = int((cohort["commit_count"] == 1).sum())
    flow["high_effort_prs"] = int(cohort["high_effort"].sum())
    flow["prs_with_any_feedback"] = int(cohort["any_feedback"].sum())
    flow["cohort_repositories"] = int(cohort["repo_id"].nunique())
    return cohort.reset_index(drop=True), flow


def make_pipeline(numeric_features: list[str]) -> Pipeline:
    transformers = []
    if numeric_features:
        numeric = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric, numeric_features))
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers.append(("categorical", categorical, CATEGORICAL_CONTROLS))
    preprocessor = ColumnTransformer(transformers)
    model = LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def out_of_fold_predictions(
    frame: pd.DataFrame,
    numeric_features: list[str],
    target: str,
    splits: int = 5,
    fold_out: np.ndarray | None = None,
) -> np.ndarray:
    """Out-of-fold scores; when ``fold_out`` is given, each row's held-out fold index is written into it."""
    y = frame[target].astype(int).to_numpy()
    groups = frame["repo_id"].to_numpy()
    features = frame[numeric_features + CATEGORICAL_CONTROLS]
    predictions = np.full(len(frame), np.nan)
    cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(cv.split(features, y, groups)):
        pipeline = make_pipeline(numeric_features)
        pipeline.fit(features.iloc[train], y[train])
        predictions[test] = pipeline.predict_proba(features.iloc[test])[:, 1]
        if fold_out is not None:
            fold_out[test] = fold
    if np.isnan(predictions).any():
        raise RuntimeError("Out-of-fold prediction vector is incomplete")
    return predictions


def model_metrics(y: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, predictions)),
        "average_precision": float(average_precision_score(y, predictions)),
        "brier_score": float(brier_score_loss(y, predictions)),
    }


def grouped_auc(frame: pd.DataFrame, score_column: str, group_column: str, target: str, min_group: int) -> pd.DataFrame:
    rows = []
    for group, subset in frame.groupby(group_column):
        if len(subset) < min_group or subset[target].nunique() < 2:
            continue
        rows.append(
            {
                group_column: group,
                "n": len(subset),
                "positive_rate": float(subset[target].mean()),
                "roc_auc": float(roc_auc_score(subset[target], subset[score_column])),
            }
        )
    return pd.DataFrame(rows)


def same_fold_grouped_auc(
    frame: pd.DataFrame, score_column: str, group_column: str, target: str, min_group: int,
    fold_column: str = "cv_fold",
) -> pd.DataFrame:
    """Group AUC computed inside each CV fold, then averaged with pair weights.

    Out-of-fold scores come from separately fitted fold models whose scales differ,
    so pooling them across folds can distort a group's AUC. Each fold's held-out
    rows for the group are scored on their own (folds lacking both classes are
    skipped) and weighted by n_pos * n_neg. The pooled AUC is kept as roc_auc_pooled.
    """
    rows = []
    for group, subset in frame.groupby(group_column):
        if len(subset) < min_group or subset[target].nunique() < 2:
            continue
        weighted, total_pairs, folds_used = 0.0, 0, 0
        for _, fold in subset.groupby(fold_column):
            positives = int(fold[target].sum())
            pairs = positives * (len(fold) - positives)
            if pairs == 0:
                continue
            weighted += pairs * roc_auc_score(fold[target], fold[score_column])
            total_pairs += pairs
            folds_used += 1
        rows.append(
            {
                group_column: group,
                "n": len(subset),
                "positive_rate": float(subset[target].mean()),
                "roc_auc": float(weighted / total_pairs) if total_pairs else np.nan,
                "roc_auc_pooled": float(roc_auc_score(subset[target], subset[score_column])),
                "n_folds_used": folds_used,
            }
        )
    return pd.DataFrame(rows)


def policy_metrics(
    frame: pd.DataFrame,
    score: np.ndarray | pd.Series,
    label: str,
    policy: str,
    tie_break: str = "size_desc",
) -> list[dict[str, float | str | int]]:
    ranked = frame[[label, "feedback_events", "total_changes"]].copy()
    ranked["score"] = np.asarray(score)
    rng = np.random.default_rng(SEED)
    ranked["random_key"] = rng.random(len(ranked))
    if tie_break == "size_desc":
        ranked = ranked.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
    elif tie_break == "size_asc":
        ranked = ranked.sort_values(["score", "total_changes"], ascending=[False, True], kind="mergesort")
    elif tie_break == "random":
        ranked = ranked.sort_values(["score", "random_key"], ascending=[False, False], kind="mergesort")
    else:
        raise ValueError(tie_break)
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
                "tie_break": tie_break,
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


def per_repo_policy_metrics(
    frame: pd.DataFrame, score: np.ndarray | pd.Series, label: str, policy: str
) -> list[dict[str, float | str | int]]:
    """Escalate the top share of each repository's own queue (deployment-realistic)."""
    work = frame[["repo_id", label, "feedback_events", "total_changes"]].copy()
    work["score"] = np.asarray(score)
    positives = work[label].sum()
    total_effort = work["feedback_events"].sum()
    rows = []
    for capacity in (0.10, 0.20, 0.30):
        flagged_parts = []
        for _, subset in work.groupby("repo_id", sort=False):
            take = int(np.floor(len(subset) * capacity))
            if take == 0:
                continue
            ranked = subset.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
            flagged_parts.append(ranked.head(take))
        flagged = pd.concat(flagged_parts) if flagged_parts else work.iloc[0:0]
        true_positive = flagged[label].sum()
        rows.append(
            {
                "policy": policy,
                "capacity_pct": int(capacity * 100),
                "flagged_prs": int(len(flagged)),
                "realized_flag_share": float(len(flagged) / len(work)),
                "precision": float(true_positive / len(flagged)) if len(flagged) else np.nan,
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
    replicates: int,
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


def gate_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gates = {
        "hard_gate_v2_any_of_five": "hard_gate",
        "hard_gate_v1_compound": "hard_gate_v1",
        "touches_auth": "touches_auth",
        "touches_migration": "touches_migration",
        "touches_ci": "touches_ci",
        "touches_dependencies": "touches_dependencies",
        "test_deletion_flag": "test_deletion_flag",
    }
    for name, column in gates.items():
        flagged = frame[frame[column].astype(bool)]
        unflagged = frame[~frame[column].astype(bool)]
        rows.append(
            {
                "gate": name,
                "scope": "all",
                "flag_rate": float(frame[column].astype(bool).mean()),
                "flagged_prs": int(len(flagged)),
                "high_effort_rate_flagged": float(flagged["high_effort"].mean()) if len(flagged) else np.nan,
                "high_effort_rate_unflagged": float(unflagged["high_effort"].mean()) if len(unflagged) else np.nan,
            }
        )
    for agent, subset in frame.groupby("agent"):
        flagged = subset[subset["hard_gate"].astype(bool)]
        unflagged = subset[~subset["hard_gate"].astype(bool)]
        rows.append(
            {
                "gate": "hard_gate_v2_any_of_five",
                "scope": str(agent),
                "flag_rate": float(subset["hard_gate"].astype(bool).mean()),
                "flagged_prs": int(len(flagged)),
                "high_effort_rate_flagged": float(flagged["high_effort"].mean()) if len(flagged) else np.nan,
                "high_effort_rate_unflagged": float(unflagged["high_effort"].mean()) if len(unflagged) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def gate_queue_overlap(
    frame: pd.DataFrame, score: np.ndarray | pd.Series, capacity: float = 0.20
) -> pd.DataFrame:
    """How many gate-flagged PRs an effort-triage queue would fail to escalate."""
    work = frame[["repo_id", "total_changes"]].copy()
    work["score"] = np.asarray(score)
    top = int(np.floor(len(work) * capacity))
    global_order = work.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
    in_global = work.index.isin(global_order.head(top).index)
    per_repo_index = []
    for _, subset in work.groupby("repo_id", sort=False):
        take = int(np.floor(len(subset) * capacity))
        if take:
            ranked = subset.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
            per_repo_index.extend(ranked.head(take).index)
    in_per_repo = work.index.isin(per_repo_index)

    gates = {
        "hard_gate_v2_any_of_five": "hard_gate",
        "touches_auth": "touches_auth",
        "touches_migration": "touches_migration",
        "touches_ci": "touches_ci",
        "touches_dependencies": "touches_dependencies",
        "test_deletion_flag": "test_deletion_flag",
    }
    rows = []
    for name, column in gates.items():
        flagged = frame[column].astype(bool).to_numpy()
        total = int(flagged.sum())
        rows.append(
            {
                "gate": name,
                "capacity_pct": int(capacity * 100),
                "flagged_prs": total,
                "missed_by_global_queue": float((flagged & ~in_global).sum() / total) if total else np.nan,
                "missed_by_per_repo_queue": float((flagged & ~in_per_repo).sum() / total) if total else np.nan,
            }
        )
    return pd.DataFrame(rows)



def cumulative_diff(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-commit file rows into each PR's cumulative diff against its base.

    rows holds one row per commit and file (pr_id, filename, status, additions,
    deletions), ordered by commit within each PR. Additions and deletions are
    summed per file. Whether the PR created a file is read from the file's
    statuses in the range (rename-aware first status): it did when the first
    status is "added", or when the first status is "renamed" and a later status at
    that path is "added", because the renamed-in content left the path before the
    re-add and the final file is the PR's own. A PR-created file whose last status
    is "removed" is dropped, since against the base it never existed. Any other
    file gets status "added" when PR-created, "removed" when its last status is
    removed, and its last status otherwise. So a base file that is removed,
    re-added and removed again counts as removed, and a file the PR added and later
    removed does not count at all. Limitation: pr_commit_details has no
    previous_filename column, so rename sources are invisible. A rename shows only
    as a "renamed" row at its destination; a renamed-in path is read as carrying
    base content unless it is re-added later, and one that ends removed without a
    re-add counts as a removed file. Missing statuses are skipped, as groupby
    first and last skip them. Reversals are not cancelled: a file that is
    modified and later restored to its base content keeps its summed lines and
    still counts as touched, so later cumulative states are approximate.
    """
    per_file = rows.assign(added=rows["status"].eq("added")).groupby(["pr_id", "filename"], sort=False).agg(
        first_status=("status", "first"),
        last_status=("status", "last"),
        added_in_pr=("added", "max"),
        additions=("additions", "sum"),
        deletions=("deletions", "sum"),
    )
    # A first status of "renamed" cannot itself be an add, so any add on the path is a later re-add.
    created = per_file["first_status"].eq("added") | (per_file["first_status"].eq("renamed") & per_file["added_in_pr"])
    removed = per_file["last_status"].eq("removed")
    status = per_file["last_status"].mask(removed, "removed").mask(created, "added")
    per_file = per_file.assign(status=status)[~(created & removed)]
    return per_file.reset_index()[["pr_id", "filename", "status", "additions", "deletions"]]


def cumulative_gate_flags(
    details: pd.DataFrame, cohort: pd.DataFrame, history_filter: str = "all_commits"
) -> dict[str, pd.DataFrame]:
    """Gate flags of each cohort PR's cumulative diff at the opening commit, at the end, and ever.

    details holds per-commit file rows (pr_id, sha, commit_order, filename, status,
    additions, deletions), commit_order being the commit's listed position in its
    PR; cohort holds id and opening_commit_order. Rows before the opening commit
    are ignored. history_filter "all_commits" keeps every in-range commit;
    "merge_excluded" also drops the rows of merge-message commits (details then
    needs a boolean merge_message column) except the PR's own opening commit,
    whose rows are always kept so the opening flags stay the cohort's. Returns
    boolean frames indexed by cohort id with one column per gate. "opening" and
    "final" apply aggregate_change_features to cumulative_diff of the opening
    commit and of the whole kept range. "ever" is true when the gate holds in the
    cumulative diff after any kept commit from the opening one onward; it comes
    from replaying each PR commit by commit, and the replay must reproduce the
    opening and final flags exactly or this raises. "final" is approximate,
    because cumulative_diff does not cancel exact reversals.
    """
    gates = ["hard_gate", "touches_auth", "touches_migration", "touches_ci", "touches_dependencies", "test_deletion_flag"]
    details = details.merge(cohort[["id", "opening_commit_order"]], left_on="pr_id", right_on="id", how="inner")
    details = details[details["commit_order"] >= details["opening_commit_order"]].copy()
    if history_filter == "merge_excluded":
        # The opening commit is the cohort's declared checkpoint, so it stays even when its message reads as a merge.
        opening_commit = details["commit_order"] == details["opening_commit_order"]
        details = details[~details["merge_message"].astype(bool) | opening_commit].copy()
    elif history_filter != "all_commits":
        raise ValueError(f"Unknown history_filter: {history_filter}")
    details["filename"] = details["filename"].fillna("(unknown)").astype(str)
    for column in ("additions", "deletions"):
        details[column] = pd.to_numeric(details[column], errors="coerce").fillna(0).clip(lower=0)
    # Same duplicate rule as aggregate_change_features: keep the largest row per commit and file.
    # The stable sort makes tied duplicates resolve by input order rather than by sort internals.
    details["line_changes"] = details["additions"] + details["deletions"]
    details = details.sort_values("line_changes", ascending=False, kind="mergesort").drop_duplicates(["pr_id", "sha", "filename"])
    details = details.sort_values(["pr_id", "commit_order"], kind="mergesort").reset_index(drop=True)

    checkpoints = {
        "opening": details[details["commit_order"] == details["opening_commit_order"]],
        "final": details,
    }
    flags = {}
    for name, rows in checkpoints.items():
        features = aggregate_change_features(cumulative_diff(rows)).set_index("pr_id")[gates]
        flags[name] = features.reindex(cohort["id"], fill_value=0).astype(bool)

    # Replay: after each row the file takes the state cumulative_diff would give it
    # over the rows so far, and the PR's totals move by the file's new contribution
    # minus its previous one, so running sums give the totals after every commit.
    keys = [details["pr_id"], details["filename"]]
    status = details["status"]
    seen = status.notna().groupby(keys, sort=False).cummax()
    first = status.groupby(keys, sort=False).transform("first").where(seen)
    last = status.groupby(keys, sort=False).ffill()
    readded = status.eq("added").groupby(keys, sort=False).cummax()
    created = first.eq("added") | (first.eq("renamed") & readded)
    present = ~(created & last.eq("removed"))
    names = details["filename"].unique()
    paths = pd.DataFrame([path_attributes(name) for name in names], index=names).loc[details["filename"]]
    test_file = present & paths["is_test"].to_numpy()
    contribution = pd.DataFrame({
        "auth": present & paths["is_auth"].to_numpy(),
        "migration": present & paths["is_migration"].to_numpy(),
        "ci": present & paths["is_ci"].to_numpy(),
        "dependencies": present & paths["is_dependency"].to_numpy(),
        "removed_tests": test_file & last.eq("removed"),
        "test_additions": details["additions"].groupby(keys, sort=False).cumsum().where(test_file, 0),
        "test_deletions": details["deletions"].groupby(keys, sort=False).cumsum().where(test_file, 0),
    }).astype(float)
    delta = contribution - contribution.groupby(keys, sort=False).shift(1).fillna(0)
    totals = delta.groupby([details["pr_id"], details["commit_order"]]).sum().groupby(level="pr_id").cumsum()
    replay = pd.DataFrame({
        "touches_auth": totals["auth"] > 0,
        "touches_migration": totals["migration"] > 0,
        "touches_ci": totals["ci"] > 0,
        "touches_dependencies": totals["dependencies"] > 0,
        "test_deletion_flag": (totals["removed_tests"] > 0) | (totals["test_deletions"] > totals["test_additions"]),
    })
    replay["hard_gate"] = replay.any(axis=1)
    replay = replay[gates]
    opening_key = pd.MultiIndex.from_arrays(
        [cohort["id"].to_numpy(), cohort["opening_commit_order"].to_numpy()], names=["pr_id", "commit_order"]
    )
    replayed = {
        "opening": replay.reindex(opening_key, fill_value=False),
        "final": replay.groupby(level="pr_id").last().reindex(cohort["id"], fill_value=False),
    }
    for name, frame in replayed.items():
        if not np.array_equal(frame.to_numpy(dtype=bool), flags[name].to_numpy(dtype=bool)):
            raise RuntimeError(f"Commit replay disagrees with the {name} cumulative diff flags")
    flags["ever"] = replay.groupby(level="pr_id").any().reindex(cohort["id"], fill_value=False)
    return flags


def gate_emergence(cohort: pd.DataFrame, data_dir: Path, opening_on_merge_out: Path | None = None) -> pd.DataFrame:
    """How many ever-gated PRs acquire their first gate after the opening commit.

    Estimand (primary): a PR is ever gated when the gate holds in its cumulative
    diff against the PR base after some commit from the opening (first non-empty)
    one onward. first_gate_after_opening counts ever-gated PRs not gated at the
    opening checkpoint and share_of_ever_emerging_later is its share of
    ever_gated. Commits are ordered by pr_commits listing position. At commit k
    the cumulative diff is every file touched in the kept commits up to k, minus
    files the PR created and later removed, with additions and deletions summed
    per file, so a removed test file counts only if it existed at the PR base
    (cumulative_diff states the base-existence rule and its rename limitation).
    Path and test taxonomies come from aggregate_change_features, so the opening
    checkpoint reproduces the cohort's checkpoint flags
    (opening_checkpoint_mismatches counts any disagreement).

    Merge commits: AIDev records no commit parents, so a commit counts as a merge
    commit when its message begins with "Merge ". This is an attribution
    heuristic. A merge that brings the base branch in carries changes the PR did
    not author, but a merge commit can also carry conflict-resolution edits that
    are the PR's own, and messages are editable, so a merge with a rewritten
    message is missed and a non-merge commit worded like one is caught. Each gate
    is reported under two history_filter values: "merge_excluded" (primary) drops
    the file rows of merge-message commits after the opening commit, and
    "all_commits" keeps every commit (the earlier measure). The opening commit is
    the cohort's declared checkpoint and is always kept, even when its message
    reads as a merge. merge_commits_excluded counts the commits the row's filter
    drops; prs_with_merge_commits counts cohort PRs with any merge-message commit
    from the opening one onward, opening commits included, and is the same under
    both filters. When opening_on_merge_out is given, the PRs whose opening
    commit is a merge-message commit are written there with the listed position
    of their first non-empty non-merge commit from the opening one onward
    (empty when there is none).

    The final-state columns (suffix _approx) read the last cumulative state:
    final_gated_approx, first_gate_after_opening_final_approx (gated there but not
    at the opening checkpoint), share_of_final_emerging_later_approx, and
    ever_gated_not_final_approx (ever gated but not in the last state). They are
    approximate because exact reversals are not cancelled: a file restored to its
    base content still counts as touched. A bounded diagnostic in the analysis
    protocol quantifies this. Only the emergence counts are reported: gates that
    appear in later commits are partly responses to review, so they are not
    decision-time information and are not used for the attention or policy
    analyses.
    """
    definition = (
        "ever: gate holds in the cumulative diff against the PR base after some commit from the opening one onward; "
        "final: last cumulative state, approximate (exact reversals are not cancelled)"
    )
    commits = pd.read_parquet(data_dir / "pr_commits.parquet", columns=["pr_id", "sha", "message"])
    commits["commit_order"] = commits.groupby("pr_id", sort=False).cumcount()
    # No parent records exist, so the message prefix is the only merge signal available.
    commits["merge_message"] = commits["message"].fillna("").astype(str).str.startswith("Merge ").astype(bool)
    commits = commits.groupby(["pr_id", "sha"], sort=False, as_index=False).agg(
        commit_order=("commit_order", "min"), merge_message=("merge_message", "max")
    )
    details = pd.read_parquet(
        data_dir / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "status", "additions", "deletions"],
    )
    details = details.merge(commits, on=["pr_id", "sha"], how="inner")

    in_range = commits.merge(cohort[["id", "opening_commit_order"]], left_on="pr_id", right_on="id", how="inner")
    in_range = in_range[in_range["commit_order"] >= in_range["opening_commit_order"]]
    merges = in_range[in_range["merge_message"]]
    opening_merge = merges["commit_order"] == merges["opening_commit_order"]
    excluded = {"merge_excluded": int((~opening_merge).sum()), "all_commits": 0}

    rows = []
    for history_filter in ("merge_excluded", "all_commits"):
        flags = cumulative_gate_flags(details, cohort, history_filter)
        for gate in flags["final"].columns:
            at_checkpoint = flags["opening"][gate].to_numpy()
            ever = flags["ever"][gate].to_numpy()
            final = flags["final"][gate].to_numpy()
            emerging = int((ever & ~at_checkpoint).sum())
            emerging_final = int((final & ~at_checkpoint).sum())
            rows.append({
                "gate": gate,
                "history_filter": history_filter,
                "gated_at_checkpoint": int(at_checkpoint.sum()),
                "ever_gated": int(ever.sum()),
                "first_gate_after_opening": emerging,
                "share_of_ever_emerging_later": float(emerging / ever.sum()) if ever.sum() else np.nan,
                "final_gated_approx": int(final.sum()),
                "first_gate_after_opening_final_approx": emerging_final,
                "share_of_final_emerging_later_approx": float(emerging_final / final.sum()) if final.sum() else np.nan,
                "ever_gated_not_final_approx": int((ever & ~final).sum()),
                "opening_checkpoint_mismatches": int((at_checkpoint != cohort[gate].astype(bool).to_numpy()).sum()),
                "merge_commits_excluded": excluded[history_filter],
                "prs_with_merge_commits": int(merges["pr_id"].nunique()),
                "definition": definition,
            })

    if opening_on_merge_out is not None:
        # Non-empty is judged as select_opening_commits judges it: summed clipped lines over the commit's rows.
        additions = pd.to_numeric(details["additions"], errors="coerce").fillna(0).clip(lower=0)
        deletions = pd.to_numeric(details["deletions"], errors="coerce").fillna(0).clip(lower=0)
        totals = details.assign(line_changes=additions + deletions).groupby(["pr_id", "sha"], sort=False, as_index=False)["line_changes"].sum()
        listed = in_range.merge(totals, on=["pr_id", "sha"], how="inner")
        later = listed[(listed["line_changes"] > 0) & ~listed["merge_message"]]
        first_nonmerge = later.groupby("pr_id")["commit_order"].min().rename("first_nonmerge_commit_order")
        opening_on_merge = cohort.loc[
            cohort["id"].isin(merges.loc[opening_merge, "pr_id"]),
            ["id", "agent", "high_effort", "hard_gate", "opening_commit_order"],
        ].join(first_nonmerge, on="id")
        opening_on_merge["first_nonmerge_commit_order"] = opening_on_merge["first_nonmerge_commit_order"].astype("Int64")
        opening_on_merge_out.parent.mkdir(parents=True, exist_ok=True)
        opening_on_merge.to_csv(opening_on_merge_out, index=False)
    return pd.DataFrame(rows)

def agent_descriptives(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("agent")
        .agg(
            prs=("id", "size"),
            high_effort_rate=("high_effort", "mean"),
            any_feedback_rate=("any_feedback", "mean"),
            opened_by_later_commit=("opening_commit_order", lambda s: float((s > 0).mean())),
            median_total_changes=("total_changes", "median"),
            median_file_count=("file_count", "median"),
            single_commit_share=("commit_count", lambda s: float((s == 1).mean())),
        )
        .reset_index()
    )


def make_figures(policy: pd.DataFrame, gradient: pd.DataFrame, within_repo: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    palette = {
        "Reviewability points": "#0072B2",
        "Learned reviewability model": "#009E73",
        "Size-only model": "#D55E00",
        "Context-only model": "#CC79A7",
    }
    styles = {
        "Reviewability points": "-",
        "Learned reviewability model": "-",
        "Size-only model": "--",
        "Context-only model": ":",
    }
    markers = {
        "Reviewability points": "o",
        "Learned reviewability model": "o",
        "Size-only model": "s",
        "Context-only model": "^",
    }

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    primary = policy[policy["tie_break"] == "size_desc"]
    for policy_name, group in primary.groupby("policy"):
        if policy_name not in palette:
            continue
        ax.plot(
            group["capacity_pct"],
            group["feedback_coverage"] * 100,
            marker=markers.get(policy_name, "o"),
            linestyle=styles.get(policy_name, "-"),
            linewidth=2.5,
            markersize=7,
            label=policy_name,
            color=palette.get(policy_name),
        )
    ax.plot([5, 10, 20, 30], [5, 10, 20, 30], linestyle="--", color="#777777", label="Random allocation")
    ax.set(xlabel="PRs escalated (%)", ylabel="Human-feedback events covered (%)")
    ax.set_xlim(4, 31)
    ax.set_ylim(0, 100)
    ax.legend(frameon=True, fontsize=15)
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
        axis.tick_params(axis="x", rotation=25, labelsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "budget_gradient.png", dpi=220)
    plt.close(fig)

    if len(within_repo):
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        order = [m for m in MODEL_FEATURES if m in set(within_repo["model"])]
        labels = {"Context-only model": "Context\nonly", "Size-only model": "Size\nonly",
                  "Size + topology model": "Size +\ntopology", "Learned reviewability model": "Full\nreviewability"}
        sns.boxplot(data=within_repo, x="model", y="roc_auc", order=order, color="#88BBDD", ax=ax)
        ax.axhline(0.5, linestyle="--", color="#777777")
        ax.set(xlabel="", ylabel="Within-repo out-of-fold AUC")
        ax.set_xticklabels([labels.get(m, m) for m in order])
        fig.tight_layout()
        fig.savefig(output_dir / "within_repo_auc.png", dpi=220)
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

    cohort, flow = load_cohort(args.data_dir, args.output_dir / "tables" / "snapshot_ordering.csv")

    predictions: dict[str, np.ndarray] = {}
    # Fold assignment depends only on the outcome and repo groups, so it is shared by every model.
    cv_fold = np.full(len(cohort), -1)
    metrics_rows = []
    for model_name, feature_list in MODEL_FEATURES.items():
        prediction = out_of_fold_predictions(cohort, feature_list, "high_effort", fold_out=cv_fold)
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
                "opening_commit_order",
                "total_changes",
                "file_count",
                "human_issue_comments",
                "human_reviews",
                "human_inline_comments",
                "feedback_events",
                "any_feedback",
                "any_formal_review",
                "high_effort",
                "reviewability_points",
                "hard_gate",
                "hard_gate_v1",
                "test_line_deletion_flag",
            ]
            + REVIEWABILITY_FEATURES
        )
    )
    analysis_matrix = cohort[artifact_columns].copy()
    for model_name, prediction in predictions.items():
        column_name = model_name.lower().replace(" ", "_").replace("+", "plus")
        analysis_matrix[f"oof_{column_name}"] = prediction
    analysis_matrix["cv_fold"] = cv_fold
    analysis_matrix.to_parquet(output_dir / "analysis_matrix.parquet", index=False)

    within_repo_frames = []
    within_agent_frames = []
    for model_name in MODEL_FEATURES:
        column_name = f"oof_{model_name.lower().replace(' ', '_').replace('+', 'plus')}"
        repo_table = grouped_auc(analysis_matrix, column_name, "repo_id", "high_effort", min_group=10)
        repo_table["model"] = model_name
        within_repo_frames.append(repo_table)
        agent_table = same_fold_grouped_auc(analysis_matrix, column_name, "agent", "high_effort", min_group=50)
        agent_table["model"] = model_name
        within_agent_frames.append(agent_table)
    # Raw size ranked descending, an unfitted within-repository reference: the
    # fitted size model's pooled coefficients can run against the local direction.
    raw_size_table = grouped_auc(analysis_matrix, "total_changes", "repo_id", "high_effort", min_group=10)
    raw_size_table["model"] = "Raw size (descending)"
    within_repo_frames.append(raw_size_table)
    within_repo = pd.concat(within_repo_frames, ignore_index=True)
    within_repo.to_csv(table_dir / "within_repo_auc.csv", index=False)
    within_agent = pd.concat(within_agent_frames, ignore_index=True)
    within_agent.to_csv(table_dir / "within_agent_auc.csv", index=False)
    within_repo_summary = (
        within_repo.groupby("model")["roc_auc"].agg(["count", "mean", "median"]).reset_index()
    )
    within_repo_summary.to_csv(table_dir / "within_repo_auc_summary.csv", index=False)

    policies = []
    policies.extend(
        policy_metrics(cohort, cohort["reviewability_points"], "high_effort", "Reviewability points")
    )
    for tie_break in ("size_asc", "random"):
        policies.extend(
            policy_metrics(
                cohort,
                cohort["reviewability_points"],
                "high_effort",
                "Reviewability points",
                tie_break=tie_break,
            )
        )
    for model_name in ("Context-only model", "Size-only model", "Learned reviewability model"):
        policies.extend(policy_metrics(cohort, predictions[model_name], "high_effort", model_name))
    policy_table = pd.DataFrame(policies)
    policy_table.to_csv(table_dir / "policy_simulation.csv", index=False)

    per_repo_rows = []
    for model_name in ("Context-only model", "Size-only model", "Learned reviewability model"):
        per_repo_rows.extend(per_repo_policy_metrics(cohort, predictions[model_name], "high_effort", model_name))
    per_repo_rows.extend(
        per_repo_policy_metrics(cohort, cohort["reviewability_points"], "high_effort", "Reviewability points")
    )
    per_repo_rows.extend(
        per_repo_policy_metrics(cohort, cohort["feedback_events"], "high_effort", "Oracle")
    )
    per_repo_table = pd.DataFrame(per_repo_rows)
    per_repo_table.to_csv(table_dir / "per_repo_policy_simulation.csv", index=False)

    policies.extend(policy_metrics(cohort, cohort["feedback_events"], "high_effort", "Oracle"))
    policy_table = pd.DataFrame(policies)
    policy_table.to_csv(table_dir / "policy_simulation.csv", index=False)

    # Global coverage at the capacity the per-repo queue actually realizes at 20%,
    # so the matched-capacity comparison in the paper regenerates from this script.
    realized_row = per_repo_table[
        (per_repo_table["policy"] == "Learned reviewability model") & (per_repo_table["capacity_pct"] == 20)
    ]
    realized_share = float(realized_row["realized_flag_share"].iloc[0])
    matched_rows = []
    total_effort = cohort["feedback_events"].sum()
    for policy_name, score in [
        ("Context-only model", predictions["Context-only model"]),
        ("Size-only model", predictions["Size-only model"]),
        ("Learned reviewability model", predictions["Learned reviewability model"]),
        ("Oracle", cohort["feedback_events"].to_numpy()),
    ]:
        ranked = cohort[["feedback_events", "total_changes"]].copy()
        ranked["score"] = np.asarray(score)
        ranked = ranked.sort_values(["score", "total_changes"], ascending=[False, False], kind="mergesort")
        take = int(np.floor(len(ranked) * realized_share))
        matched_rows.append(
            {
                "policy": policy_name,
                "capacity_share": realized_share,
                "feedback_coverage": float(ranked.head(take)["feedback_events"].sum() / total_effort),
            }
        )
    pd.DataFrame(matched_rows).to_csv(table_dir / "matched_capacity_global.csv", index=False)

    bootstrap_full_vs_size = clustered_bootstrap_difference(
        cohort,
        predictions["Learned reviewability model"],
        predictions["Size-only model"],
        "high_effort",
        args.bootstrap_replicates,
    )
    bootstrap_full_vs_context = clustered_bootstrap_difference(
        cohort,
        predictions["Learned reviewability model"],
        predictions["Context-only model"],
        "high_effort",
        args.bootstrap_replicates,
    )
    bootstrap_size_vs_context = clustered_bootstrap_difference(
        cohort,
        predictions["Size-only model"],
        predictions["Context-only model"],
        "high_effort",
        args.bootstrap_replicates,
    )
    bootstrap_table = pd.DataFrame(
        [
            {"comparison": "full_minus_size", **bootstrap_full_vs_size},
            {"comparison": "full_minus_context", **bootstrap_full_vs_context},
            {"comparison": "size_minus_context", **bootstrap_size_vs_context},
        ]
    )
    bootstrap_table.to_csv(table_dir / "auc_increment_bootstrap.csv", index=False)

    robustness_rows = []
    subsets = {
        "all_closed_noninstant": cohort,
        "opened_by_first_commit": cohort[cohort["opening_commit_order"] == 0].copy(),
        "opened_by_later_commit": cohort[cohort["opening_commit_order"] > 0].copy(),
        "single_commit_closed_noninstant": cohort[cohort["commit_count"] == 1].copy(),
    }
    for cohort_name, subset in subsets.items():
        for target in ["high_effort", "any_feedback", "any_formal_review"]:
            if subset[target].nunique() < 2:
                continue
            for model_name in ("Context-only model", "Size-only model", "Learned reviewability model"):
                prediction = out_of_fold_predictions(subset, MODEL_FEATURES[model_name], target)
                robustness_rows.append(
                    {
                        "cohort": cohort_name,
                        "target": target,
                        "model": model_name,
                        "n": len(subset),
                        "positive_rate": float(subset[target].mean()),
                        **model_metrics(subset[target], prediction),
                    }
                )
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(table_dir / "robustness_checks.csv", index=False)

    coefficients = fit_coefficient_table(cohort, "high_effort")
    coefficients.to_csv(table_dir / "full_model_coefficients.csv", index=False)
    gradient = budget_gradient(cohort)
    gradient.to_csv(table_dir / "budget_gradient.csv", index=False)
    gates = gate_analysis(cohort)
    gates.to_csv(table_dir / "gate_analysis.csv", index=False)
    overlap = gate_queue_overlap(cohort, predictions["Learned reviewability model"])
    overlap.to_csv(table_dir / "gate_queue_overlap.csv", index=False)
    emergence = gate_emergence(cohort, args.data_dir, table_dir / "gate_emergence_opening_on_merge.csv")
    emergence.to_csv(table_dir / "gate_emergence.csv", index=False)
    descriptives = agent_descriptives(cohort)
    descriptives.to_csv(table_dir / "agent_descriptives.csv", index=False)
    make_figures(policy_table, gradient, within_repo, figure_dir)

    static_20 = policy_table[
        (policy_table["policy"] == "Reviewability points") & (policy_table["capacity_pct"] == 20)
    ]
    summary = {
        "dataset": {
            "name": "AIDev",
            "revision": SNAPSHOT_REVISION,
            "license": "CC BY 4.0",
        },
        "snapshot_definition": "first non-empty listed commit (v2); v1 first-listed-commit results in robustness_checks.csv cohorts",
        "cohort_flow": flow,
        "primary_outcome": {
            "definition": "at least two observed human feedback events",
            "positive_rate": float(cohort["high_effort"].mean()),
        },
        "models": model_table.set_index("model").to_dict(orient="index"),
        "within_repo_auc_summary": within_repo_summary.set_index("model").to_dict(orient="index"),
        "auc_increments": {
            "full_minus_size": bootstrap_full_vs_size,
            "full_minus_context": bootstrap_full_vs_context,
            "size_minus_context": bootstrap_size_vs_context,
        },
        "static_points_tie_break_coverage_at_20pct": {
            str(row["tie_break"]): float(row["feedback_coverage"]) for _, row in static_20.iterrows()
        },
        "hard_gate_v2": {
            "flag_rate": float(cohort["hard_gate"].mean()),
            "high_effort_rate_flagged": float(cohort.loc[cohort["hard_gate"] == 1, "high_effort"].mean()),
            "high_effort_rate_not_flagged": float(cohort.loc[cohort["hard_gate"] == 0, "high_effort"].mean()),
        },
        "limitations": [
            "AIDev does not provide commit timestamps; the first non-empty listed commit is an opening-snapshot proxy and may postdate early human feedback for agents that open placeholder commits.",
            "PRs whose commits are all empty are excluded from the cohort; exclusion counts are reported in cohort_flow.",
            "User-type metadata can misclassify service accounts; outcomes exclude Bot accounts and the PR author but may retain automation labeled as User.",
            "The retrospective policy simulation estimates triage utility, not the causal effect of enforcing a budget.",
            "Repository-grouped cross-validation tests transfer to held-out repositories but does not establish production impact.",
            "The single-commit sensitivity cohort conditions on final commit count, which can be affected by review feedback.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
