"""Two pre-emptive robustness analyses for the SANER submission.

1. Stronger learner: gradient-boosted trees (HistGradientBoostingClassifier)
   under the identical repository-grouped out-of-fold protocol, pooled and
   within-repository. Answers "would a richer model find diff signal that
   logistic regression misses?"
2. Temporal-split replication: 80/20 chronological split (the evaluation
   setting of the closest prior work) with the same feature sets. Answers
   "is the 0.82-vs-0.96 gap about features or about evaluation setting?"

Outputs: results_v2/tables/learner_robustness.csv, temporal_split.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from run_analysis_v2 import (
    CATEGORICAL_CONTROLS,
    MODEL_FEATURES,
    SEED,
    load_cohort,
    make_pipeline,
)


def hgb_pipeline(numeric_features: list[str]) -> Pipeline:
    transformers = []
    if numeric_features:
        transformers.append(("numeric", "passthrough", numeric_features))
    transformers.append(
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_CONTROLS)
    )
    preprocessor = ColumnTransformer(transformers)
    model = HistGradientBoostingClassifier(random_state=SEED)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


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
    for model_name, feature_list in MODEL_FEATURES.items():
        for learner, builder in (("logistic", make_pipeline), ("hist_gradient_boosting", hgb_pipeline)):
            oof = grouped_oof(cohort, feature_list, target, builder)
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
    print("done", flush=True)


if __name__ == "__main__":
    main()
