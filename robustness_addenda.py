"""Two pre-emptive robustness analyses for the SANER submission.

1. Stronger learner: gradient-boosted trees (HistGradientBoostingClassifier)
   under the identical repository-grouped out-of-fold protocol, pooled and
   within-repository. Answers "would a richer model find diff signal that
   logistic regression misses?"
2. Temporal-split replication: 80/20 chronological split (the evaluation
   setting of the closest prior work) with the same feature sets. Answers
   "is the 0.82-vs-0.96 gap about features or about evaluation setting?"
3. Out-of-fold scores on the main analysis folds for the revision-time RQ3
   sensitivity analysis in revision_addenda.py: the boosted classifier and
   two Poisson-loss boosted regressors fit on the feedback-event count.

Outputs: results_v2/tables/learner_robustness.csv, temporal_split.csv,
learner_oof_scores.csv, count_target_models.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from run_analysis_v2 import (
    CATEGORICAL_CONTROLS,
    MODEL_FEATURES,
    REVIEWABILITY_FEATURES,
    SEED,
    load_cohort,
    make_pipeline,
)


def hgb_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(("numeric", "passthrough", numeric_features))
    transformers.append(
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_CONTROLS)
    )
    return ColumnTransformer(transformers)


def hgb_pipeline(numeric_features: list[str]) -> Pipeline:
    model = HistGradientBoostingClassifier(random_state=SEED)
    return Pipeline([("preprocessor", hgb_preprocessor(numeric_features)), ("model", model)])


def hgb_poisson_pipeline(numeric_features: list[str]) -> Pipeline:
    # Same preprocessing as hgb_pipeline; the Poisson loss fits the feedback-event
    # count itself instead of the thresholded high_effort label.
    model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    return Pipeline([("preprocessor", hgb_preprocessor(numeric_features)), ("model", model)])


def grouped_oof(frame: pd.DataFrame, numeric_features: list[str], target: str, builder) -> np.ndarray:
    y = frame[target].astype(int).to_numpy()
    groups = frame["repo_id"].to_numpy()
    features = frame[numeric_features + CATEGORICAL_CONTROLS]
    predictions = np.full(len(frame), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, test in cv.split(features, y, groups):
        pipeline = builder(numeric_features)
        pipeline.fit(features.iloc[train], y[train])
        predictions[test] = pipeline.predict_proba(features.iloc[test])[:, 1]
    if np.isnan(predictions).any():
        raise RuntimeError("incomplete OOF vector")
    return predictions


def within_repo_summary(frame: pd.DataFrame, score: np.ndarray, target: str) -> tuple[int, float, float]:
    aucs = []
    work = frame.assign(_score=score)
    for _, subset in work.groupby("repo_id"):
        if len(subset) >= 10 and subset[target].nunique() == 2:
            aucs.append(roc_auc_score(subset[target], subset["_score"]))
    values = np.asarray(aucs)
    return len(values), float(values.mean()), float(np.median(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    args = parser.parse_args()

    cohort, _ = load_cohort(args.data_dir)
    prs = pd.read_parquet(args.data_dir / "pull_request.parquet", columns=["id", "created_at"])
    prs["created_at"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    cohort = cohort.merge(prs, on="id", how="left", suffixes=("", "_pr"))
    created = "created_at" if "created_at" in cohort.columns else "created_at_pr"

    target = "high_effort"
    table_dir = args.output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stronger learner under the identical grouped protocol.
    rows = []
    learner_oof = {}
    for model_name, feature_list in MODEL_FEATURES.items():
        for learner, builder in (("logistic", make_pipeline), ("hist_gradient_boosting", hgb_pipeline)):
            oof = grouped_oof(cohort, feature_list, target, builder)
            learner_oof[(model_name, learner)] = oof
            n_repos, wr_mean, wr_median = within_repo_summary(cohort, oof, target)
            rows.append(
                {
                    "model": model_name,
                    "learner": learner,
                    "pooled_roc_auc": float(roc_auc_score(cohort[target], oof)),
                    "pooled_average_precision": float(average_precision_score(cohort[target], oof)),
                    "within_repo_n": n_repos,
                    "within_repo_mean_auc": wr_mean,
                    "within_repo_median_auc": wr_median,
                }
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(table_dir / "learner_robustness.csv", index=False)

    # 2. Temporal 80/20 chronological split (prior work's setting).
    ordered = cohort.sort_values(created, kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * 0.8)
    train, test = ordered.iloc[:cut], ordered.iloc[cut:]
    temporal_rows = []
    for model_name, feature_list in MODEL_FEATURES.items():
        for learner, builder in (("logistic", make_pipeline), ("hist_gradient_boosting", hgb_pipeline)):
            pipeline = builder(feature_list)
            pipeline.fit(train[feature_list + CATEGORICAL_CONTROLS], train[target])
            scores = pipeline.predict_proba(test[feature_list + CATEGORICAL_CONTROLS])[:, 1]
            temporal_rows.append(
                {
                    "model": model_name,
                    "learner": learner,
                    "train_n": len(train),
                    "test_n": len(test),
                    "test_positive_rate": float(test[target].mean()),
                    "roc_auc": float(roc_auc_score(test[target], scores)),
                    "average_precision": float(average_precision_score(test[target], scores)),
                }
            )
            print(temporal_rows[-1], flush=True)
    pd.DataFrame(temporal_rows).to_csv(table_dir / "temporal_split.csv", index=False)

    # 3. OOF scores for the revision-time sensitivity analysis of RQ3: local
    # policy utility with a nonlinear learner (hgb_full) and with a count
    # objective (poisson_full, poisson_context). Every model is fit on the
    # classifier folds (stratified on high_effort, grouped by repo), not on folds
    # re-stratified by the count, so the scores line up with cv_fold in the matrix.
    y_binary = cohort[target].astype(int).to_numpy()
    counts = cohort["feedback_events"].to_numpy()
    groups = cohort["repo_id"].to_numpy()
    features = cohort[REVIEWABILITY_FEATURES + CATEGORICAL_CONTROLS]
    specs = {
        "hgb_full": (hgb_pipeline, REVIEWABILITY_FEATURES),
        "poisson_full": (hgb_poisson_pipeline, REVIEWABILITY_FEATURES),
        "poisson_context": (hgb_poisson_pipeline, []),
    }
    scores = {name: np.full(len(cohort), np.nan) for name in specs}
    fold_ids = np.full(len(cohort), -1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(cv.split(features, y_binary, groups)):
        fold_ids[test] = fold
        for name, (builder, feature_list) in specs.items():
            model_features = cohort[feature_list + CATEGORICAL_CONTROLS]
            pipeline = builder(feature_list)
            if name == "hgb_full":
                pipeline.fit(model_features.iloc[train], y_binary[train])
                scores[name][test] = pipeline.predict_proba(model_features.iloc[test])[:, 1]
            else:
                pipeline.fit(model_features.iloc[train], counts[train])
                scores[name][test] = pipeline.predict(model_features.iloc[test])
    if any(np.isnan(values).any() for values in scores.values()):
        raise RuntimeError("incomplete OOF vector")
    # The fresh classifier fit must reproduce the learner-block OOF exactly, and
    # the folds must be the ones run_analysis_v2.py recorded in cv_fold.
    if not np.array_equal(scores["hgb_full"], learner_oof[("Learned reviewability model", "hist_gradient_boosting")]):
        raise RuntimeError("hgb_full differs from the learner-block OOF")
    matrix = pd.read_parquet(args.output_dir / "analysis_matrix.parquet", columns=["id", "cv_fold"])
    if not np.array_equal(matrix["id"].to_numpy(), cohort["id"].to_numpy()):
        raise RuntimeError("cohort order differs from analysis_matrix")
    if not np.array_equal(matrix["cv_fold"].to_numpy(), fold_ids):
        raise RuntimeError("folds differ from analysis_matrix cv_fold")
    print({"fold_check": "cv_fold equal on all rows", "rows": len(cohort)}, flush=True)

    pd.DataFrame({"id": cohort["id"].to_numpy(), **scores}).to_csv(
        table_dir / "learner_oof_scores.csv", index=False
    )
    hgb_auc = float(roc_auc_score(y_binary, scores["hgb_full"]))
    print({"model": "hgb_full", "pooled_roc_auc_vs_high_effort": hgb_auc}, flush=True)
    count_rows = []
    for name in ("poisson_full", "poisson_context"):
        count_rows.append(
            {
                "model": name,
                "pooled_roc_auc_vs_high_effort": float(roc_auc_score(y_binary, scores[name])),
                "spearman_vs_feedback_events": float(spearmanr(scores[name], counts).statistic),
                "mean_predicted_events": float(scores[name].mean()),
            }
        )
        print(count_rows[-1], flush=True)
    pd.DataFrame(count_rows).to_csv(table_dir / "count_target_models.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
