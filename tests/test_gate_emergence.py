import numpy as np
import pandas as pd

from reviewability.features import aggregate_change_features
from run_analysis_v2 import cumulative_diff, cumulative_gate_flags, gate_emergence

GATES = ["hard_gate", "touches_auth", "touches_migration", "touches_ci", "touches_dependencies", "test_deletion_flag"]
COLUMNS = ["pr_id", "sha", "commit_order", "filename", "status", "additions", "deletions"]


def history(pr_id, steps):
    """Detail rows from (commit_order, filename, status, additions, deletions) steps."""
    return pd.DataFrame(
        [(pr_id, f"{pr_id}-{order}", order, name, status, adds, dels) for order, name, status, adds, dels in steps],
        columns=COLUMNS,
    )


def cohort_for(details, opening=None):
    opening = opening or {}
    ids = details["pr_id"].drop_duplicates()
    return pd.DataFrame({"id": ids, "opening_commit_order": [opening.get(pr_id, 0) for pr_id in ids]})


def diff_row(diff, filename):
    match = diff[diff["filename"] == filename]
    return match.iloc[0] if len(match) else None


def test_base_test_file_removed_readded_removed_counts_as_removed():
    # Base file removed, re-added, removed again: it existed at base and ends deleted.
    # Line counts are chosen with net additions so only the removed status can raise the flag.
    test_file = "src/elements/__tests__/Footer.test.js"
    details = history(
        1,
        [
            (0, test_file, "removed", 0, 5),
            (1, test_file, "added", 40, 0),
            (2, test_file, "modified", 30, 0),
            (3, test_file, "removed", 0, 10),
        ],
    )
    diff = cumulative_diff(details)
    row = diff_row(diff, test_file)
    assert row is not None and row["status"] == "removed"
    assert (row["additions"], row["deletions"]) == (70, 15)
    features = aggregate_change_features(diff).set_index("pr_id")
    assert features.loc[1, "removed_test_files"] == 1
    flags = cumulative_gate_flags(details, cohort_for(details))
    assert flags["final"].loc[1, "test_deletion_flag"]
    assert flags["final"].loc[1, "hard_gate"]


def test_file_added_then_removed_is_dropped():
    test_file = "tests/test_cache.py"
    details = history(
        2,
        [
            (0, "src/main.py", "modified", 4, 1),
            (0, test_file, "added", 20, 0),
            (1, test_file, "modified", 5, 2),
            (2, test_file, "removed", 0, 23),
        ],
    )
    diff = cumulative_diff(details)
    assert diff_row(diff, test_file) is None
    assert diff_row(diff, "src/main.py")["status"] == "modified"
    flags = cumulative_gate_flags(details, cohort_for(details))
    assert not flags["final"].loc[2, "test_deletion_flag"]


def test_renamed_in_path_readded_then_removed_is_dropped():
    # The renamed-in content leaves before the re-add, so the final file is the PR's own.
    # Kept, its summed lines (89 added, 91 deleted) would raise the net-deletion trigger.
    test_file = "src/components/__tests__/Menu.test.tsx"
    details = history(
        3,
        [
            (0, "src/main.py", "modified", 4, 1),
            (1, test_file, "renamed", 6, 8),
            (2, test_file, "added", 83, 0),
            (3, test_file, "removed", 0, 83),
        ],
    )
    diff = cumulative_diff(details)
    assert diff_row(diff, test_file) is None
    flags = cumulative_gate_flags(details, cohort_for(details))
    assert not flags["final"].loc[3, "test_deletion_flag"]
    assert not flags["final"].loc[3, "hard_gate"]


def test_renamed_in_path_removed_without_readd_counts_as_removed():
    # Without a re-add the renamed-in path carries base content, so its removal deletes a base test.
    test_file = "src/components/__tests__/Menu.test.tsx"
    details = history(
        4,
        [
            (0, test_file, "renamed", 10, 0),
            (1, test_file, "removed", 0, 5),
        ],
    )
    diff = cumulative_diff(details)
    assert diff_row(diff, test_file)["status"] == "removed"
    flags = cumulative_gate_flags(details, cohort_for(details))
    assert flags["final"].loc[4, "test_deletion_flag"]


def test_modified_only_file_keeps_last_status_with_summed_lines():
    details = history(
        5,
        [
            (0, "src/app.py", "modified", 3, 1),
            (0, "lib/util.py", "renamed", 1, 1),
            (1, "src/app.py", "modified", 4, 2),
            (1, "lib/util.py", "modified", 2, 0),
            (2, "src/app.py", "modified", 0, 5),
        ],
    )
    diff = cumulative_diff(details)
    app = diff_row(diff, "src/app.py")
    assert app["status"] == "modified"
    assert (app["additions"], app["deletions"]) == (7, 8)
    util = diff_row(diff, "lib/util.py")
    assert util["status"] == "modified"
    assert (util["additions"], util["deletions"]) == (3, 1)


def test_opening_checkpoint_equals_opening_commit_alone():
    details = pd.concat(
        [
            # Opens at commit 1; the test removal in commit 0 precedes the opening and is ignored.
            history(
                6,
                [
                    (0, "tests/test_old.py", "removed", 0, 30),
                    (1, "src/auth/session.py", "modified", 5, 1),
                    (1, "package.json", "modified", 1, 1),
                    (2, ".github/workflows/ci.yml", "added", 10, 0),
                    (2, "db/migrations/001.sql", "added", 5, 0),
                ],
            ),
            history(
                7,
                [
                    (0, "tests/test_api.py", "removed", 0, 12),
                    (0, "src/main.py", "added", 9, 0),
                    (1, "tests/test_api.py", "added", 12, 0),
                    (1, "src/security/oauth/token.ts", "modified", 2, 2),
                ],
            ),
            history(8, [(0, "README.md", "modified", 1, 1), (1, "yarn.lock", "modified", 3, 3)]),
        ],
        ignore_index=True,
    )
    cohort = cohort_for(details, opening={6: 1})
    flags = cumulative_gate_flags(details, cohort)
    opening_rows = details.merge(cohort, left_on=["pr_id", "commit_order"], right_on=["id", "opening_commit_order"])
    alone = aggregate_change_features(opening_rows[COLUMNS]).set_index("pr_id")[GATES]
    alone = alone.reindex(cohort["id"], fill_value=0).astype(bool)
    assert flags["opening"].equals(alone)
    assert flags["opening"].loc[6, "touches_auth"] and not flags["opening"].loc[6, "test_deletion_flag"]
    assert flags["final"].loc[6, "touches_ci"] and not flags["opening"].loc[6, "touches_ci"]
    assert flags["opening"].loc[7, "test_deletion_flag"] and not flags["final"].loc[7, "test_deletion_flag"]


def test_gate_present_only_mid_pr_counts_as_ever_gated_not_final(tmp_path):
    details = pd.concat(
        [
            # Auth file added after the opening commit and removed again: gated mid-PR only.
            history(
                11,
                [
                    (0, "src/main.py", "modified", 4, 1),
                    (1, "src/auth/login.py", "added", 30, 0),
                    (2, "src/auth/login.py", "removed", 0, 30),
                ],
            ),
            history(12, [(0, "src/security/oauth/token.ts", "modified", 2, 1), (1, "src/main.py", "modified", 1, 1)]),
            history(13, [(0, "src/main.py", "modified", 1, 0)]),
        ],
        ignore_index=True,
    )
    details[["pr_id", "sha"]].drop_duplicates().to_parquet(tmp_path / "pr_commits.parquet", index=False)
    details[["sha", "pr_id", "filename", "status", "additions", "deletions"]].to_parquet(
        tmp_path / "pr_commit_details.parquet", index=False
    )
    cohort = cohort_for(details)
    opening = aggregate_change_features(details[details["commit_order"] == 0]).set_index("pr_id")[GATES]
    cohort = cohort.join(opening, on="id")

    table = gate_emergence(cohort, tmp_path).set_index("gate")
    assert table.columns.tolist() == [
        "gated_at_checkpoint",
        "gated_cumulative",
        "first_gate_after_opening",
        "share_of_cumulative_emerging_later",
        "definition",
        "opening_checkpoint_mismatches",
        "ever_gated",
        "first_gate_after_opening_ever",
        "share_of_ever_emerging_later",
        "ever_gated_not_final",
    ]
    for gate in ("touches_auth", "hard_gate"):
        row = table.loc[gate]
        assert row["gated_at_checkpoint"] == 1
        assert row["gated_cumulative"] == 1
        assert row["first_gate_after_opening"] == 0
        assert row["ever_gated"] == 2
        assert row["first_gate_after_opening_ever"] == 1
        assert row["share_of_ever_emerging_later"] == 0.5
        assert row["ever_gated_not_final"] == 1
        assert row["opening_checkpoint_mismatches"] == 0
    assert table.loc["touches_ci", "ever_gated"] == 0


def test_replay_matches_cumulative_diff_at_every_commit():
    # Random histories, including placeholder rows and missing statuses, and rows
    # before a later opening commit. cumulative_gate_flags raises if its replay misses the
    # opening or final flags; "ever" is checked against the diff of every commit prefix.
    rng = np.random.default_rng(7)
    paths = [
        "tests/test_core.py",
        "src/__tests__/view.test.js",
        "src/auth/token.py",
        "db/migrations/002.sql",
        "package.json",
        ".github/workflows/build.yml",
        "src/main.py",
        None,
    ]
    statuses = ["added", "modified", "removed", "renamed", None]
    frames, opening = [], {}
    for pr_id in range(100, 180):
        opening[pr_id] = int(rng.integers(0, 2))
        # Few paths per PR and up to eight commits, so paths see long status sequences.
        pool = rng.choice(len(paths), size=3, replace=False)
        steps = []
        for order in range(int(rng.integers(opening[pr_id] + 1, 9))):
            for path in rng.choice(pool, size=int(rng.integers(1, 3)), replace=False):
                name = paths[path]
                if name is None:
                    steps.append((order, None, None, np.nan, np.nan))
                else:
                    steps.append((order, name, statuses[rng.integers(0, 5)], int(rng.integers(0, 20)), int(rng.integers(0, 20))))
        frames.append(history(pr_id, steps))
    details = pd.concat(frames, ignore_index=True)
    cohort = cohort_for(details, opening)
    flags = cumulative_gate_flags(details, cohort)

    clean = details.merge(cohort, left_on="pr_id", right_on="id")
    clean = clean[clean["commit_order"] >= clean["opening_commit_order"]].copy()
    clean["filename"] = clean["filename"].fillna("(unknown)")
    clean[["additions", "deletions"]] = clean[["additions", "deletions"]].fillna(0)
    prefixes = []
    for (pr_id, last), _ in clean.groupby(["pr_id", "commit_order"]):
        prefix = clean[(clean["pr_id"] == pr_id) & (clean["commit_order"] <= last)].sort_values("commit_order", kind="mergesort")
        prefixes.append(prefix.assign(pr_id=pr_id * 1000 + last))
    per_prefix = aggregate_change_features(cumulative_diff(pd.concat(prefixes))).set_index("pr_id")[GATES].astype(bool)
    brute = per_prefix.groupby(per_prefix.index // 1000).any().reindex(cohort["id"], fill_value=False)
    assert flags["ever"].to_numpy().tolist() == brute.to_numpy().tolist()
    for name in ("opening", "final"):
        assert not (flags[name] & ~flags["ever"]).to_numpy().any()
    assert (flags["ever"] & ~flags["final"]).to_numpy().any()
