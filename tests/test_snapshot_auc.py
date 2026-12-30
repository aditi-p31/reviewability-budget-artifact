import pandas as pd

from snapshot_auc import snapshot_features


def test_features_come_from_the_chosen_commit_and_missing_rows_are_empty():
    commits = pd.DataFrame({"pr_id": [1, 1, 2], "sha": ["a", "b", "c"], "commit_order": [0, 1, 0]})
    details = pd.DataFrame({"pr_id": [1, 1], "sha": ["a", "b"], "filename": ["src/x.py", "src/y.py"],
                            "status": ["modified", "modified"], "additions": [0, 7], "deletions": [0, 3]})
    first = snapshot_features(commits, details, pd.DataFrame({"pr_id": [1, 2], "commit_order": [0, 0]}))
    later = snapshot_features(commits, details, pd.DataFrame({"pr_id": [2, 1], "commit_order": [0, 1]}))
    assert first["total_changes"].tolist() == [0, 0]
    assert later["total_changes"].tolist() == [0, 10]
