import pandas as pd

from reviewability.features import aggregate_change_features, normalized_entropy, path_attributes


def test_path_taxonomy_detects_control_plane_risks():
    workflow = path_attributes(".github/workflows/release.yml")
    assert workflow["is_ci"] is True
    assert workflow["is_config"] is True

    dependency = path_attributes("services/api/package-lock.json")
    assert dependency["is_dependency"] is True

    auth = path_attributes("src/security/oauth/token.ts")
    assert auth["is_auth"] is True
    assert auth["is_source"] is True


def test_normalized_entropy_has_expected_bounds():
    assert normalized_entropy(pd.Series([10])) == 0.0
    assert normalized_entropy(pd.Series([5, 5])) == 1.0
    value = normalized_entropy(pd.Series([9, 1]))
    assert 0 < value < 1


def test_aggregate_features_and_points_are_monotonic_for_larger_change():
    details = pd.DataFrame(
        [
            {
                "pr_id": 1,
                "sha": "a",
                "filename": "src/main.py",
                "status": "modified",
                "additions": 10,
                "deletions": 2,
            },
            {
                "pr_id": 2,
                "sha": "b",
                "filename": "src/security/auth.py",
                "status": "modified",
                "additions": 600,
                "deletions": 100,
            },
            {
                "pr_id": 2,
                "sha": "b",
                "filename": "db/migrations/001.sql",
                "status": "added",
                "additions": 80,
                "deletions": 0,
            },
        ]
    )
    features = aggregate_change_features(details).set_index("pr_id")
    assert features.loc[1, "file_count"] == 1
    assert features.loc[2, "module_count"] == 2
    assert features.loc[2, "touches_auth"]
    assert features.loc[2, "touches_migration"]
    assert features.loc[2, "hard_gate"] == 1
    assert features.loc[2, "reviewability_points"] > features.loc[1, "reviewability_points"]


def test_test_deletion_flag_requires_net_shrink_or_removed_file():
    grow = pd.DataFrame(
        [
            {
                "pr_id": 10,
                "sha": "d",
                "filename": "tests/test_api.py",
                "status": "modified",
                "additions": 30,
                "deletions": 5,
            }
        ]
    )
    features = aggregate_change_features(grow).set_index("pr_id")
    assert features.loc[10, "test_line_deletion_flag"] == 1
    assert features.loc[10, "test_deletion_flag"] == 0

    shrink = pd.DataFrame(
        [
            {
                "pr_id": 11,
                "sha": "e",
                "filename": "tests/test_api.py",
                "status": "modified",
                "additions": 2,
                "deletions": 40,
            }
        ]
    )
    features = aggregate_change_features(shrink).set_index("pr_id")
    assert features.loc[11, "test_deletion_flag"] == 1

    removed = pd.DataFrame(
        [
            {
                "pr_id": 12,
                "sha": "f",
                "filename": "tests/test_api.py",
                "status": "removed",
                "additions": 0,
                "deletions": 200,
            }
        ]
    )
    features = aggregate_change_features(removed).set_index("pr_id")
    assert features.loc[12, "test_deletion_flag"] == 1


def test_hard_gate_v2_triggers_on_each_independent_area():
    rows = [
        {"pr_id": 20, "sha": "g", "filename": ".github/workflows/ci.yml", "status": "modified", "additions": 5, "deletions": 1},
        {"pr_id": 21, "sha": "h", "filename": "package-lock.json", "status": "modified", "additions": 100, "deletions": 80},
        {"pr_id": 22, "sha": "i", "filename": "src/login/session.ts", "status": "modified", "additions": 12, "deletions": 3},
        {"pr_id": 23, "sha": "j", "filename": "src/app/page.tsx", "status": "modified", "additions": 12, "deletions": 3},
    ]
    features = aggregate_change_features(pd.DataFrame(rows)).set_index("pr_id")
    assert features.loc[20, "hard_gate"] == 1  # CI alone triggers v2
    assert features.loc[20, "hard_gate_v1"] == 0  # v1 needed deps AND ci
    assert features.loc[21, "hard_gate"] == 1  # dependencies alone triggers v2
    assert features.loc[22, "touches_auth"]  # widened auth taxonomy catches login paths
    assert features.loc[22, "hard_gate"] == 1
    assert features.loc[23, "hard_gate"] == 0


def test_duplicate_file_rows_do_not_double_count():
    row = {
        "pr_id": 3,
        "sha": "c",
        "filename": "src/app.py",
        "status": "modified",
        "additions": 20,
        "deletions": 5,
    }
    features = aggregate_change_features(pd.DataFrame([row, row])).set_index("pr_id")
    assert features.loc[3, "total_changes"] == 25
    assert features.loc[3, "file_count"] == 1
