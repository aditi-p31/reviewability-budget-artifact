from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

import numpy as np
import pandas as pd


TEST_RE = re.compile(
    r"(^|/)(tests?|specs?|__tests__)(/|$)|(^|/)(test_[^/]+|[^/]+_(test|spec))\.[^/]+$|\.(test|spec)\.",
    re.IGNORECASE,
)
DOC_RE = re.compile(r"(^|/)(docs?|documentation)(/|$)|(^|/)readme([._-]|$)|\.(md|rst|adoc)$", re.IGNORECASE)
CI_RE = re.compile(
    r"(^|/)\.github/workflows/|(^|/)\.circleci/|(^|/)\.buildkite/|(^|/)\.gitlab-ci|(^|/)jenkinsfile$|(^|/)azure-pipelines",
    re.IGNORECASE,
)
MIGRATION_RE = re.compile(r"(^|/)(migrations?|db/migrate|schema)(/|$)|\.(ddl|sql)$", re.IGNORECASE)
AUTH_RE = re.compile(
    r"(^|/|[_-])(auth|authn|authz|authentication|authorization|oauth|sso|saml|jwt|login|"
    r"password|passwd|secrets?|security|permissions?|acl|credentials?|crypto|encrypt|encryption)"
    r"(/|[_-]|\.)",
    re.IGNORECASE,
)
API_RE = re.compile(
    r"(^|/)(api|apis|routes?|controllers?|endpoints?|openapi|swagger|proto)(/|$)|\.(proto)$",
    re.IGNORECASE,
)
GENERATED_RE = re.compile(
    r"(^|/)(dist|build|vendor|third_party|node_modules|generated)(/|$)|\.(min\.js|map)$",
    re.IGNORECASE,
)

DEPENDENCY_NAMES = {
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "pyproject.toml",
    "poetry.lock",
    "pipfile",
    "pipfile.lock",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "gradle.lockfile",
    "go.mod",
    "go.sum",
    "cargo.toml",
    "cargo.lock",
    "composer.json",
    "composer.lock",
    "gemfile",
    "gemfile.lock",
}
SOURCE_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".dart",
    ".ex",
    ".exs",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".jsx",
    ".kt",
    ".kts",
    ".php",
    ".pl",
    ".py",
    ".r",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".sol",
    ".swift",
    ".ts",
    ".tsx",
    ".vue",
}
CONFIG_EXTENSIONS = {".conf", ".ini", ".json", ".toml", ".yaml", ".yml"}


def path_attributes(filename: str) -> dict[str, object]:
    """Return deterministic, path-only reviewability attributes."""
    normalized = str(filename or "").replace("\\", "/").strip("/")
    lower = normalized.lower()
    path = PurePosixPath(normalized or "(unknown)")
    basename = path.name.lower()
    suffix = path.suffix.lower()
    parts = [part for part in path.parts if part not in {"", "."}]
    module = parts[0].lower() if len(parts) > 1 else "(root)"

    dependency = basename in DEPENDENCY_NAMES or basename.startswith("requirements") and basename.endswith(".txt")
    config = suffix in CONFIG_EXTENSIONS or "config" in basename
    is_test = bool(TEST_RE.search(lower))
    is_doc = bool(DOC_RE.search(lower))
    return {
        "module": module,
        "extension": suffix or "(none)",
        "path_depth": max(1, len(parts)),
        "is_test": is_test,
        "is_doc": is_doc,
        "is_ci": bool(CI_RE.search(lower)),
        "is_dependency": dependency,
        "is_config": config,
        "is_migration": bool(MIGRATION_RE.search(lower)),
        "is_auth": bool(AUTH_RE.search(f"/{lower}/")),
        "is_api": bool(API_RE.search(lower)),
        "is_generated": bool(GENERATED_RE.search(lower)),
        "is_source": suffix in SOURCE_EXTENSIONS and not is_test,
    }


def normalized_entropy(weights: pd.Series) -> float:
    values = weights.to_numpy(dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) <= 1:
        return 0.0
    probabilities = values / values.sum()
    return float(-(probabilities * np.log(probabilities)).sum() / math.log(len(probabilities)))


def aggregate_change_features(details: pd.DataFrame) -> pd.DataFrame:
    """Aggregate file-level change rows to one reviewability record per PR."""
    required = {"pr_id", "filename", "additions", "deletions", "status"}
    missing = required - set(details.columns)
    if missing:
        raise ValueError(f"Missing required detail columns: {sorted(missing)}")

    work = details.copy()
    work["filename"] = work["filename"].fillna("(unknown)").astype(str)
    work["additions"] = pd.to_numeric(work["additions"], errors="coerce").fillna(0).clip(lower=0)
    work["deletions"] = pd.to_numeric(work["deletions"], errors="coerce").fillna(0).clip(lower=0)
    work["line_changes"] = work["additions"] + work["deletions"]
    # Duplicate file rows can occur in imported artifacts. Keep the largest row for a commit/file pair.
    dedupe_keys = [key for key in ["pr_id", "sha", "filename"] if key in work.columns]
    work = work.sort_values("line_changes", ascending=False).drop_duplicates(dedupe_keys, keep="first")

    attrs = pd.DataFrame([path_attributes(name) for name in work["filename"]], index=work.index)
    work = pd.concat([work, attrs], axis=1)
    work["weight"] = work["line_changes"].where(work["line_changes"] > 0, 1.0)

    module_changes = work.groupby(["pr_id", "module"], sort=False)["weight"].sum()
    module_features = module_changes.groupby(level=0).agg(
        module_count="size",
        max_module_weight="max",
        total_module_weight="sum",
    )
    module_features["dispersion_entropy"] = module_changes.groupby(level=0).apply(normalized_entropy)
    module_features["max_module_share"] = (
        module_features["max_module_weight"] / module_features["total_module_weight"]
    )
    module_features = module_features.drop(columns=["max_module_weight", "total_module_weight"])

    grouped = work.groupby("pr_id", sort=False)
    base = grouped.agg(
        additions=("additions", "sum"),
        deletions=("deletions", "sum"),
        total_changes=("line_changes", "sum"),
        file_count=("filename", "nunique"),
        extension_count=("extension", "nunique"),
        mean_path_depth=("path_depth", "mean"),
        max_path_depth=("path_depth", "max"),
        new_file_fraction=("status", lambda s: float((s == "added").mean())),
        deleted_file_fraction=("status", lambda s: float((s == "removed").mean())),
        generated_file_fraction=("is_generated", "mean"),
        touches_tests=("is_test", "max"),
        touches_docs=("is_doc", "max"),
        touches_ci=("is_ci", "max"),
        touches_dependencies=("is_dependency", "max"),
        touches_config=("is_config", "max"),
        touches_migration=("is_migration", "max"),
        touches_auth=("is_auth", "max"),
        touches_api=("is_api", "max"),
        touches_source=("is_source", "max"),
    )

    file_weights = work.groupby(["pr_id", "filename"], sort=False)["weight"].sum()
    file_share = file_weights.groupby(level=0).max() / file_weights.groupby(level=0).sum()
    base["max_file_share"] = file_share

    for category in ["test", "doc", "source"]:
        mask = work[f"is_{category}"]
        numerator = work.loc[mask].groupby("pr_id")["line_changes"].sum()
        base[f"{category}_change_ratio"] = (numerator / base["total_changes"].replace(0, np.nan)).fillna(0)

    test_deletions = work.loc[work["is_test"]].groupby("pr_id")["deletions"].sum()
    base["test_deletions"] = test_deletions.reindex(base.index, fill_value=0)
    test_additions = work.loc[work["is_test"]].groupby("pr_id")["additions"].sum()
    base["test_additions"] = test_additions.reindex(base.index, fill_value=0)
    removed_tests = work.loc[work["is_test"] & (work["status"] == "removed")].groupby("pr_id").size()
    base["removed_test_files"] = removed_tests.reindex(base.index, fill_value=0)
    base = base.join(module_features, how="left")
    base["code_without_test"] = (base["touches_source"] & ~base["touches_tests"]).astype(int)
    # v1 semantic (kept for comparison): any deleted line inside a test file, including routine edits.
    base["test_line_deletion_flag"] = (base["test_deletions"] > 0).astype(int)
    # v2 semantic: a test file was removed, or test lines shrank on net.
    base["test_deletion_flag"] = (
        (base["removed_test_files"] > 0) | (base["test_deletions"] > base["test_additions"])
    ).astype(int)
    critical = ["touches_ci", "touches_dependencies", "touches_migration", "touches_auth", "touches_api"]
    base["critical_area_count"] = base[critical].astype(int).sum(axis=1)
    base["log_total_changes"] = np.log1p(base["total_changes"])
    base["log_file_count"] = np.log1p(base["file_count"])
    base["reviewability_points"] = reviewability_points(base)
    # v1 gate (compound dependency rule, line-level test flag) retained for comparison.
    base["hard_gate_v1"] = (
        base["touches_auth"]
        | base["touches_migration"]
        | base["test_line_deletion_flag"].astype(bool)
        | (base["touches_dependencies"] & base["touches_ci"])
    ).astype(int)
    # v2 gate: five independent noncompensatory triggers, matching the described policy.
    base["hard_gate"] = (
        base["touches_auth"]
        | base["touches_migration"]
        | base["touches_ci"]
        | base["touches_dependencies"]
        | base["test_deletion_flag"].astype(bool)
    ).astype(int)
    return base.reset_index()


def _threshold_points(values: pd.Series, thresholds: tuple[float, ...]) -> pd.Series:
    return sum((values > threshold).astype(int) for threshold in thresholds)


def reviewability_points(features: pd.DataFrame) -> pd.Series:
    """Unfitted, monotonic points policy used for retrospective simulation."""
    points = _threshold_points(features["total_changes"], (50, 200, 500, 1000))
    points += _threshold_points(features["file_count"], (3, 6, 12, 25))
    points += _threshold_points(features["module_count"], (1, 3, 5))
    points += ((features["module_count"] >= 3) & (features["dispersion_entropy"] >= 0.75)).astype(int)
    points += 2 * features["critical_area_count"].astype(int)
    points += features["touches_config"].astype(int)
    points += 2 * features["code_without_test"].astype(int)
    points += 2 * features["test_deletion_flag"].astype(int)
    points += (features["new_file_fraction"] > 0.5).astype(int)
    return points.astype(int)
