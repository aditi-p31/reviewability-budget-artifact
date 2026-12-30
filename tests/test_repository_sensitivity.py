import numpy as np
import pandas as pd
import pytest

from repository_sensitivity import (
    dominant_repository,
    gated_mix_rates,
    global_enrichment,
    global_queue,
    leave_one_out_enrichment,
    local_enrichment,
    local_queue,
    matched_load,
    repository_resamples,
)

GATE = "test_deletion_flag"


def repo(repo_id, scores, gated=(), events=(), sizes=None):
    """One repository: a score per PR, the positions that are gated, and {position: feedback events}."""
    n = len(scores)
    events = dict(events)
    return pd.DataFrame({
        "repo_id": repo_id,
        "score": np.asarray(scores, dtype=float),
        GATE: [int(i in set(gated)) for i in range(n)],
        "feedback_events": [events.get(i, 0) for i in range(n)],
        "total_changes": sizes if sizes is not None else [1] * n,
    })


def cohort(*repos):
    return pd.concat(repos, ignore_index=True)


def example():
    """Quotas 2 of 10, 1 of 5 and 0 of 4; the small repository cannot escalate anything."""
    return cohort(
        repo(30, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05], gated=(0, 1, 9), events={0: 4, 5: 6}),
        repo(10, [0.35, 0.34, 0.33, 0.32, 0.31], gated=(4,), events={0: 2, 1: 3}),
        repo(20, [0.99, 0.98, 0.97, 0.96], gated=(0,), events={0: 5}),
    )


def enrichment(frame, function, replicates=50):
    return function(frame, frame["score"].to_numpy(), GATE, repository_resamples(frame["repo_id"].nunique(), replicates))


def test_local_enrichment_uses_each_repositorys_own_quota_as_the_null():
    # Selected gated PRs: 2 of the first repository, 0 elsewhere. Expected at the quotas:
    # 0.2 * 3 + 0.2 * 1 + 0 * 1 = 0.8, so 2.5. The pooled load 3 / 19 would give 2 / (5 * 3 / 19) = 2.53.
    result = enrichment(example(), local_enrichment)
    assert result["enrichment"] == pytest.approx(2.5)
    assert result["missed"] == pytest.approx(3 / 5)


def test_local_enrichment_is_one_when_every_pr_is_gated():
    frame = example().assign(**{GATE: 1})
    result = enrichment(frame, local_enrichment)
    assert result["enrichment"] == pytest.approx(1.0)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((1.0, 1.0))


def test_global_enrichment_is_relative_to_the_realized_capacity():
    # floor(0.2 * 19) = 3 slots, taken by the small repository's 0.99, 0.98 and 0.97; one of them is gated.
    result = enrichment(example(), global_enrichment)
    assert result["enrichment"] == pytest.approx((1 / 5) / (3 / 19))
    assert result["missed"] == pytest.approx(4 / 5)


def test_resamples_follow_the_seeded_count_vector_scheme():
    rng = np.random.default_rng(42)
    expected = [np.bincount(rng.integers(0, 7, 7), minlength=7) for _ in range(4)]
    resamples = repository_resamples(7, 4)
    assert np.array_equal(resamples, expected)
    assert (resamples.sum(axis=1) == 7).all()


def test_local_interval_matches_rebuilding_each_resampled_cohort():
    frame = example()
    resamples = repository_resamples(3, 40)
    ids = sorted(frame["repo_id"].unique())
    values = []
    for counts in resamples:
        rebuilt = cohort(*[frame[frame["repo_id"] == repo_id].assign(repo_id=f"{repo_id}-{copy}")
                           for repo_id, count in zip(ids, counts) for copy in range(int(count))])
        selected = rebuilt[local_queue(rebuilt, rebuilt["score"].to_numpy())][GATE].sum()
        expected = sum(np.floor(0.2 * len(sub)) / len(sub) * sub[GATE].sum() for _, sub in rebuilt.groupby("repo_id"))
        if expected:  # undefined when only the repository without a slot was drawn
            values.append(selected / expected)
    result = local_enrichment(frame, frame["score"].to_numpy(), GATE, resamples)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(tuple(np.quantile(values, [0.025, 0.975])))


def test_queues_spend_the_same_load_and_break_ties_by_size():
    frame = cohort(
        repo(1, [0.5] * 5, sizes=[3, 9, 9, 1, 2]),
        repo(2, [0.4] * 11, sizes=list(range(11))),
        repo(3, [0.9] * 4, sizes=[50, 60, 70, 80]),
    )
    score = frame["score"].to_numpy()
    local = local_queue(frame, score)
    # One slot, then floor(2.2) = 2, then none. Equal size falls back to row order.
    assert np.flatnonzero(local).tolist() == [1, 14, 15]
    matched = global_queue(frame, score, int(local.sum()))
    assert np.flatnonzero(matched).tolist() == [17, 18, 19]


def test_matched_load_coverage():
    # 20 events. Local slots hold 4 + 2 of them; the global queue's three slots hold 5; quota-matched
    # random selection expects 0.2 * 10 + 0.2 * 5 + 0 * 5 = 3.
    frame = example()
    load = matched_load(frame, frame["score"].to_numpy(), repository_resamples(3, 50))
    assert load["load_share"] == pytest.approx(3 / 19)
    assert load["local"] == pytest.approx(6 / 20)
    assert load["global"] == pytest.approx(5 / 20)
    assert load["random"] == pytest.approx(3 / 20)


def test_leave_one_out_equals_recomputing_without_each_repository():
    rng = np.random.default_rng(0)
    frame = cohort(*[
        repo(int(r), rng.random(n), gated=np.flatnonzero(rng.random(n) < 0.3), sizes=rng.integers(1, 50, n))
        for r, n in zip(rng.permutation(12), rng.integers(1, 40, 12))
    ])
    left_out = leave_one_out_enrichment(frame, frame["score"].to_numpy(), GATE)
    assert sorted(left_out.index) == sorted(frame["repo_id"].unique())
    for removed, value in left_out.items():
        rest = frame[frame["repo_id"] != removed].reset_index(drop=True)
        assert value == pytest.approx(enrichment(rest, local_enrichment, replicates=2)["enrichment"])


def test_leave_one_out_exposes_the_repository_that_carries_the_enrichment():
    # The first repository selects 2 gated PRs against 0.4 expected; the others select what chance would.
    neutral = [repo(r, [0.9, 0.8, 0.7, 0.6, 0.5], gated=range(5)) for r in (2, 3)]
    frame = cohort(repo(1, np.linspace(0.9, 0.1, 10), gated=(0, 1)), *neutral)
    left_out = leave_one_out_enrichment(frame, frame["score"].to_numpy(), GATE)
    assert left_out.idxmin() == 1
    assert left_out[1] == pytest.approx(1.0)
    assert left_out[2] == pytest.approx(3 / 1.4)


@pytest.mark.parametrize("leader", [7, 900_000_001])
def test_dominant_repository_has_the_most_flags_not_the_most_prs(leader):
    frame = cohort(repo(5, [0.1] * 30, gated=(0,)), repo(leader, [0.1] * 6, gated=(0, 1, 2)), repo(6, [0.1] * 3))
    assert dominant_repository(frame) == leader


def test_dominant_repository_must_be_unique():
    tied = cohort(repo(1, [0.1] * 4, gated=(0, 1)), repo(2, [0.1] * 4, gated=(2, 3)))
    with pytest.raises(ValueError):
        dominant_repository(tied)
    with pytest.raises(ValueError):
        dominant_repository(tied.assign(**{GATE: 0}))


def test_counting_one_event_type_changes_the_coverage_but_not_the_queues():
    # The queues take rows 0, 1 (first repository) and 10 (second); the global queue at that load takes 15, 16, 17.
    frame = example().assign(human_reviews=0)
    frame.loc[[0, 5, 15], "human_reviews"] = [2, 1, 1]
    resamples = repository_resamples(frame["repo_id"].nunique(), 20)
    everything = matched_load(frame, frame["score"].to_numpy(), resamples)
    reviews = matched_load(frame, frame["score"].to_numpy(), resamples, "human_reviews")
    assert reviews["load_share"] == everything["load_share"]
    assert reviews["local"] == pytest.approx(2 / 4)
    assert reviews["global"] == pytest.approx(1 / 4)
    assert reviews["random"] == pytest.approx(0.2 * 3 / 4)


def test_gated_mix_rates_weight_the_ungated_rates_by_the_gated_agents():
    frame = pd.DataFrame({
        "agent": ["a"] * 6 + ["b"] * 6,
        GATE: [1, 1, 1, 0, 0, 0] + [1, 0, 0, 0, 0, 0],
        "high_effort": [1, 1, 0, 1, 0, 0] + [0, 1, 1, 1, 1, 0],
    })
    gated, ungated = gated_mix_rates(frame, GATE)
    assert gated == pytest.approx(2 / 4)
    assert ungated == pytest.approx(0.75 * 1 / 3 + 0.25 * 4 / 5)


def test_gated_mix_rates_need_an_ungated_comparison_for_every_gated_agent():
    frame = pd.DataFrame({"agent": ["a", "a", "b"], GATE: [1, 0, 1], "high_effort": [1, 0, 1]})
    with pytest.raises(ValueError):
        gated_mix_rates(frame, GATE)
