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


def write_raw(directory, details, messages=None):
    """Write the two raw tables gate_emergence reads; messages maps sha to commit message."""
    messages = messages or {}
    commits = details[["pr_id", "sha"]].drop_duplicates()
    commits = commits.assign(message=[messages.get(sha, "Update files") for sha in commits["sha"]])
    commits.to_parquet(directory / "pr_commits.parquet", index=False)
    details[["sha", "pr_id", "filename", "status", "additions", "deletions"]].to_parquet(
        directory / "pr_commit_details.parquet", index=False
    )


def cohort_with_flags(details, opening=None):
    """Cohort rows carrying the opening-commit gate flags, as load_cohort derives them."""
    cohort = cohort_for(details, opening)
    rows = details.merge(cohort, left_on=["pr_id", "commit_order"], right_on=["id", "opening_commit_order"])
    flags = aggregate_change_features(rows[COLUMNS]).set_index("pr_id")[GATES]
    return cohort.join(flags, on="id").assign(agent="Copilot", high_effort=0)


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
    write_raw(tmp_path, details)
    cohort = cohort_for(details)
    opening = aggregate_change_features(details[details["commit_order"] == 0]).set_index("pr_id")[GATES]
    cohort = cohort.join(opening, on="id")

    table = gate_emergence(cohort, tmp_path)
    assert table.columns.tolist() == [
        "gate",
        "history_filter",
        "gated_at_checkpoint",
        "ever_gated",
        "first_gate_after_opening",
        "share_of_ever_emerging_later",
        "final_gated_approx",
        "first_gate_after_opening_final_approx",
        "share_of_final_emerging_later_approx",
        "ever_gated_not_final_approx",
        "opening_checkpoint_mismatches",
        "merge_commits_excluded",
        "prs_with_merge_commits",
        "definition",
    ]
    assert table["history_filter"].tolist() == ["merge_excluded"] * 6 + ["all_commits"] * 6
    # No merge-message commits here, so both history filters give the same rows.
    excluded, kept = (
        table[table["history_filter"] == name].drop(columns="history_filter").reset_index(drop=True)
        for name in ("merge_excluded", "all_commits")
    )
    pd.testing.assert_frame_equal(excluded, kept)
    table = kept.set_index("gate")
    for gate in ("touches_auth", "hard_gate"):
        row = table.loc[gate]
        assert row["gated_at_checkpoint"] == 1
        assert row["final_gated_approx"] == 1
        assert row["first_gate_after_opening_final_approx"] == 0
        assert row["ever_gated"] == 2
        assert row["first_gate_after_opening"] == 1
        assert row["share_of_ever_emerging_later"] == 0.5
        assert row["ever_gated_not_final_approx"] == 1
        assert row["opening_checkpoint_mismatches"] == 0
    assert table.loc["touches_ci", "ever_gated"] == 0
    assert (table["merge_commits_excluded"] == 0).all() and (table["prs_with_merge_commits"] == 0).all()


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


def test_merge_message_commits_leave_the_history_but_not_the_opening_commit(tmp_path):
    details = pd.concat(
        [
            # Opens on a merge-message commit: its auth change is the checkpoint and stays;
            # the later merge that brings a CI file in is dropped.
            history(
                21,
                [
                    (0, "src/auth/session.py", "modified", 5, 1),
                    (1, ".github/workflows/ci.yml", "modified", 4, 0),
                    (2, "src/main.py", "modified", 3, 1),
                ],
            ),
            # A later merge brings a dependency change in; "Merged ..." is not a merge message and stays.
            history(
                22,
                [
                    (0, "src/parser.py", "modified", 8, 2),
                    (1, "package.json", "modified", 2, 2),
                    (2, "db/migrations/003.sql", "added", 12, 0),
                ],
            ),
            # An empty merge-message commit before the opening commit is out of range and not counted.
            history(23, [(0, "tests/test_old.py", "removed", 0, 0), (1, "README.md", "modified", 2, 1)]),
            # Opens on a merge-message commit and has no non-merge commit at all.
            history(24, [(0, "src/x.py", "modified", 1, 0)]),
        ],
        ignore_index=True,
    )
    messages = {
        "21-0": "Merge branch 'main' into feature",
        "21-1": "Merge pull request #7 from org/main",
        "22-1": "Merge remote-tracking branch 'origin/main'",
        "22-2": "Merged review suggestions",
        "23-0": "Merge branch 'main'",
        "24-0": "Merge branch 'dev'",
    }
    write_raw(tmp_path, details, messages)
    cohort = cohort_with_flags(details, opening={23: 1})
    out = tmp_path / "opening_on_merge.csv"
    table = gate_emergence(cohort, tmp_path, out)

    ever = table.pivot(index="gate", columns="history_filter", values="ever_gated")
    assert ever.loc["touches_auth"].to_dict() == {"merge_excluded": 1, "all_commits": 1}
    assert ever.loc["touches_ci"].to_dict() == {"merge_excluded": 0, "all_commits": 1}
    assert ever.loc["touches_dependencies"].to_dict() == {"merge_excluded": 0, "all_commits": 1}
    assert ever.loc["touches_migration"].to_dict() == {"merge_excluded": 1, "all_commits": 1}
    assert (table["opening_checkpoint_mismatches"] == 0).all()
    assert table.groupby("history_filter")["merge_commits_excluded"].first().to_dict() == {"merge_excluded": 2, "all_commits": 0}
    assert (table["prs_with_merge_commits"] == 3).all()

    details["merge_message"] = details["sha"].map(messages).fillna("").str.startswith("Merge ")
    kept = cumulative_gate_flags(details, cohort, "merge_excluded")
    assert kept["opening"].equals(cumulative_gate_flags(details, cohort)["opening"])
    assert kept["opening"].loc[21, "touches_auth"]

    opening_on_merge = pd.read_csv(out)
    assert opening_on_merge["id"].tolist() == [21, 24]
    assert opening_on_merge["opening_commit_order"].tolist() == [0, 0]
    assert opening_on_merge.loc[0, "first_nonmerge_commit_order"] == 2
    assert pd.isna(opening_on_merge.loc[1, "first_nonmerge_commit_order"])


def test_exact_revert_keeps_ever_trigger_and_stays_in_approximate_final_state():
    # The auth change is undone exactly, yet its summed lines keep the file in the final
    # diff: reversals are not cancelled, which is why the final-state columns are labelled
    # approximate. The net-deletion trigger is line based, so restored test lines do cancel.
    details = history(
        31,
        [
            (0, "src/main.py", "modified", 2, 1),
            (1, "src/auth/session.py", "modified", 3, 1),
            (1, "tests/test_session.py", "modified", 0, 6),
            (2, "src/auth/session.py", "modified", 1, 3),
            (2, "tests/test_session.py", "modified", 6, 0),
        ],
    )
    row = diff_row(cumulative_diff(details), "src/auth/session.py")
    assert row["status"] == "modified" and (row["additions"], row["deletions"]) == (4, 4)
    flags = cumulative_gate_flags(details, cohort_for(details))
    assert not flags["opening"].loc[31, "touches_auth"]
    assert flags["ever"].loc[31, "touches_auth"] and flags["final"].loc[31, "touches_auth"]
    assert flags["ever"].loc[31, "test_deletion_flag"] and not flags["final"].loc[31, "test_deletion_flag"]


def test_all_commits_variant_reproduces_previous_counts(tmp_path):
    # Random histories in which about 30% of commits carry a merge message, the opening
    # commit included. The expected counts are what gate_emergence returned before the
    # merge-aware change, per gate: (gated_at_checkpoint, ever_gated, first gate after the
    # opening among ever gated, final gated, first gate after the opening among final
    # gated, ever gated not final).
    previous = {
        "hard_gate": (47, 58, 11, 57, 11, 1),
        "touches_auth": (14, 22, 8, 21, 8, 1),
        "touches_migration": (6, 13, 7, 10, 5, 3),
        "touches_ci": (12, 22, 10, 22, 10, 0),
        "touches_dependencies": (12, 22, 10, 18, 8, 4),
        "test_deletion_flag": (15, 33, 18, 27, 15, 6),
    }
    rng = np.random.default_rng(11)
    paths = [
        "tests/test_core.py",
        "src/__tests__/view.test.js",
        "src/auth/token.py",
        "db/migrations/002.sql",
        "package.json",
        ".github/workflows/build.yml",
        "src/main.py",
    ]
    statuses = ["added", "modified", "removed", "renamed"]
    frames, opening, messages = [], {}, {}
    for pr_id in range(200, 260):
        opening[pr_id] = int(rng.integers(0, 2))
        pool = rng.choice(len(paths), size=3, replace=False)
        steps = []
        for order in range(int(rng.integers(opening[pr_id] + 1, 7))):
            if rng.random() < 0.3:
                messages[f"{pr_id}-{order}"] = "Merge branch 'main' into feature"
            for path in rng.choice(pool, size=int(rng.integers(1, 3)), replace=False):
                steps.append((order, paths[path], statuses[rng.integers(0, 4)], int(rng.integers(0, 20)), int(rng.integers(0, 20))))
        frames.append(history(pr_id, steps))
    details = pd.concat(frames, ignore_index=True)
    write_raw(tmp_path, details, messages)
    table = gate_emergence(cohort_with_flags(details, opening), tmp_path)

    columns = [
        "gated_at_checkpoint",
        "ever_gated",
        "first_gate_after_opening",
        "final_gated_approx",
        "first_gate_after_opening_final_approx",
        "ever_gated_not_final_approx",
    ]
    by_filter = {name: frame.set_index("gate") for name, frame in table.groupby("history_filter")}
    for gate, counts in previous.items():
        assert tuple(by_filter["all_commits"].loc[gate, columns]) == counts
    assert (table["opening_checkpoint_mismatches"] == 0).all()
    # The merge filter does change this history, so the comparison above is not vacuous.
    assert by_filter["merge_excluded"].loc["hard_gate", "ever_gated"] < previous["hard_gate"][1]
    assert (by_filter["merge_excluded"]["merge_commits_excluded"] > 0).all()
