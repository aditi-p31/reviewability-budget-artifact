"""Revision analyses addressing the internal referee round (2026-08-11).

All outputs land in results_v2/tables/. Sections map to the meta-review fix list:
- fix 5: agent-stratified gate contrasts with cluster-bootstrap CIs (gate_stratified.csv)
- fix 6: dual-control simulation, capacity vs gates vs union (dual_control_sim.csv)
- fix 7: per-repository local refits + 208-repo subset selection stats
  (local_refit.csv, within_repo_subset_summary.csv)
- fix 9: paired within-repo inference + Holm-corrected pooled increments +
  coverage CIs (within_repo_paired.csv, pooled_increment_pvalues.csv, coverage_ci.csv)
- fix 10: per-repo coverage decomposition, macro average, at-least-one variant
  (per_repo_decomposition.csv)
- fix 11: Minh-style >500-additions flag and raw-size queue (minh_baselines.csv)
- fix 12: gate prevalence among instant merges (instant_merge_gates.csv)
- r5: matched within-repository random baseline for the local queue
  (local_matched_random.csv; matched null in gate_enrichment.csv)
- r5c, revision-time sensitivity analysis (not prespecified): the GBM classifier,
  the Poisson count objective and raw size in the local-queue comparison (extra
  rows in local_matched_random.csv; local_policy_sensitivity.csv with the paired
  difference from raw-size ranking and the global queue at the same load). Needs
  tables/learner_oof_scores.csv, written by robustness_addenda.py.
- r5d, post hoc (not prespecified): fixed-cohort snapshot contrast. Same cohort,
  outcome and five-gate taxonomy; the gates are read from the first-listed commit
  and from the repaired (first non-empty) opening commit (snapshot_contrast.csv,
  snapshot_contrast_transitions.csv). Runs last and draws no random numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from reviewability.features import aggregate_change_features
from run_analysis_v2 import SEED, TOPOLOGY_FEATURES, REVIEWABILITY_FEATURES, select_opening_commits

RNG = np.random.default_rng(SEED)
B = 2000

GATES = {
    "any_of_five": "hard_gate",
    "touches_auth": "touches_auth",
    "touches_migration": "touches_migration",
    "touches_ci": "touches_ci",
    "touches_dependencies": "touches_dependencies",
    "test_deletion_flag": "test_deletion_flag",
}

OOF = {
    "Context-only model": "oof_context-only_model",
    "Size-only model": "oof_size-only_model",
    "Full model": "oof_learned_reviewability_model",
}


def cluster_bootstrap(frame: pd.DataFrame, statistic, replicates: int = B) -> np.ndarray:
    groups = frame["repo_id"].to_numpy()
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    out = []
    for _ in range(replicates):
        sampled = RNG.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_of[g] for g in sampled])
        value = statistic(frame.iloc[idx])
        if value is not None and np.isfinite(value):
            out.append(value)
    return np.asarray(out)


def coverage_at(frame: pd.DataFrame, score_col: str, capacity: float, per_repo: bool = False,
                at_least_one: bool = False) -> float:
    total = frame["feedback_events"].sum()
    if total == 0:
        return np.nan
    if not per_repo:
        k = max(1, int(np.floor(len(frame) * capacity)))
        ranked = frame.sort_values([score_col, "total_changes"], ascending=[False, False], kind="mergesort")
        return float(ranked.head(k)["feedback_events"].sum() / total)
    parts = []
    for _, sub in frame.groupby("repo_id", sort=False):
        take = int(np.floor(len(sub) * capacity))
        if at_least_one:
            take = max(1, take)
        if take:
            ranked = sub.sort_values([score_col, "total_changes"], ascending=[False, False], kind="mergesort")
            parts.append(ranked.head(take))
    flagged = pd.concat(parts) if parts else frame.iloc[0:0]
    return float(flagged["feedback_events"].sum() / total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_v2"))
    args = parser.parse_args()
    tdir = args.output_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    m = pd.read_parquet(args.output_dir / "analysis_matrix.parquet")
    m["oracle"] = m["feedback_events"]
    # GBM and Poisson-count out-of-fold scores for the r5c sensitivity rows. They
    # come from robustness_addenda.py on the same folds as the logistic models.
    # round_trip parsing keeps the scores bit-exact, so ranking ties are not
    # created or broken by the CSV step.
    learner_path = tdir / "learner_oof_scores.csv"
    if not learner_path.exists():
        raise FileNotFoundError(f"{learner_path} not found; run robustness_addenda.py first "
                                "(it writes the GBM and Poisson out-of-fold scores)")
    learner = pd.read_csv(learner_path, float_precision="round_trip")
    learner_cols = ["hgb_full", "poisson_full", "poisson_context"]
    m = m.merge(learner[["id"] + learner_cols], on="id", how="left", validate="one_to_one")
    assert m[learner_cols].notna().all().all(), "learner_oof_scores.csv is missing cohort PRs"

    # ---------- fix 5: stratified gate contrasts ----------
    rows = []
    frame_full = m
    for gate_name, col in GATES.items():
        flags = m[col].astype(bool)
        for agent, sub in m.groupby("agent"):
            f = sub[sub[col].astype(bool)]
            u = sub[~sub[col].astype(bool)]
            rows.append({
                "gate": gate_name, "scope": agent, "n_flagged": len(f),
                "rate_flagged": f["high_effort"].mean() if len(f) else np.nan,
                "rate_unflagged": u["high_effort"].mean() if len(u) else np.nan,
            })

        # Direct standardization: the stratum weights are fixed from the observed
        # data and held constant across bootstrap replicates. Recomputing them
        # inside each replicate makes the weights random, which for a gate whose
        # strata disagree in sign (e.g. test deletion) produces a badly skewed
        # interval that does not bracket the point estimate.
        fixed_weights = {
            agent: int(sub[sub[col].astype(bool)].shape[0])
            for agent, sub in frame_full.groupby("agent")
        }

        def adjusted_diff(frame, col=col, fixed_weights=fixed_weights):
            diffs, weights = [], []
            for agent, sub in frame.groupby("agent"):
                f = sub[sub[col].astype(bool)]
                u = sub[~sub[col].astype(bool)]
                if len(f) >= 5 and len(u) >= 5 and fixed_weights.get(agent, 0) > 0:
                    diffs.append(f["high_effort"].mean() - u["high_effort"].mean())
                    weights.append(fixed_weights[agent])
            if not diffs:
                return None
            return float(np.average(diffs, weights=weights))

        point = adjusted_diff(m)
        boot = cluster_bootstrap(m, adjusted_diff)
        pooled_diff = float(m.loc[flags, "high_effort"].mean() - m.loc[~flags, "high_effort"].mean())
        rows.append({
            "gate": gate_name, "scope": "agent_adjusted", "n_flagged": int(flags.sum()),
            "rate_flagged": np.nan, "rate_unflagged": np.nan,
            "pooled_diff": pooled_diff, "adjusted_diff": point,
            "adjusted_ci_low": float(np.quantile(boot, 0.025)),
            "adjusted_ci_high": float(np.quantile(boot, 0.975)),
        })
    pd.DataFrame(rows).to_csv(tdir / "gate_stratified.csv", index=False)
    print("gate_stratified done", flush=True)

    # ---------- fix 6: dual-control simulation ----------
    sim = []
    gated = m["hard_gate"].astype(bool)
    total_events = m["feedback_events"].sum()
    total_gated = int(gated.sum())
    for capacity in (0.05, 0.10, 0.20, 0.30):
        for queue in ("global", "per_repo"):
            per_repo = queue == "per_repo"
            # capacity only
            cov = coverage_at(m, OOF["Full model"], capacity, per_repo=per_repo)
            if per_repo:
                take_n = sum(int(np.floor(len(s) * capacity)) for _, s in m.groupby("repo_id"))
            else:
                take_n = max(1, int(np.floor(len(m) * capacity)))
            # gated coverage of the capacity-only queue
            if per_repo:
                parts = []
                for _, sub in m.groupby("repo_id", sort=False):
                    take = int(np.floor(len(sub) * capacity))
                    if take:
                        parts.append(sub.sort_values([OOF["Full model"], "total_changes"],
                                                     ascending=[False, False], kind="mergesort").head(take))
                cap_set = pd.concat(parts) if parts else m.iloc[0:0]
            else:
                cap_set = m.sort_values([OOF["Full model"], "total_changes"],
                                        ascending=[False, False], kind="mergesort").head(take_n)
            sim.append({
                "policy": "capacity_only", "queue": queue, "capacity_pct": int(capacity * 100),
                "load_share": len(cap_set) / len(m), "event_coverage": cov,
                "gated_pr_coverage": float(cap_set["hard_gate"].astype(bool).sum() / total_gated),
                "high_effort_recall": float(cap_set["high_effort"].sum() / m["high_effort"].sum()),
                # Enrichment: gated share of the escalated set over the gated share
                # of the cohort. 1.0 means the queue selects gated PRs exactly as
                # often as chance; the capacity queue is mildly enriched, so the
                # queue and the gates are correlated rather than independent.
                "gated_enrichment": float(
                    (cap_set["hard_gate"].astype(bool).mean() / m["hard_gate"].astype(bool).mean())
                ) if len(cap_set) else np.nan,
            })
            # Union: every gated PR is escalated (the gates are mandatory), and the
            # capacity queue fills whatever budget remains. Under repository-local
            # queues each repository gets its own budget and spends it against its
            # OWN gated count; deducting a global gate rate from every repository
            # understates the fill in gate-light repositories and can even produce a
            # union smaller than the capacity-only queue, which is impossible.
            # Where a repository's gated count exceeds its budget the union exceeds
            # the nominal capacity there: enforcing gates locally costs extra load,
            # and that is a finding rather than something to normalize away.
            remainder = m[~gated]
            budget_n = int(np.floor(len(m) * capacity))
            fill_n = max(0, budget_n - total_gated)
            if per_repo:
                parts = []
                for _, sub_all in m.groupby("repo_id", sort=False):
                    repo_budget = int(np.floor(len(sub_all) * capacity))
                    repo_gated = int(sub_all["hard_gate"].astype(bool).sum())
                    take = max(0, repo_budget - repo_gated)
                    if take:
                        sub_rem = sub_all[~sub_all["hard_gate"].astype(bool)]
                        parts.append(sub_rem.sort_values([OOF["Full model"], "total_changes"],
                                                         ascending=[False, False], kind="mergesort").head(take))
                fill = pd.concat(parts) if parts else remainder.iloc[0:0]
            else:
                fill = remainder.sort_values([OOF["Full model"], "total_changes"],
                                             ascending=[False, False], kind="mergesort").head(fill_n)
            union = pd.concat([m[gated], fill])
            sim.append({
                "policy": "gates_plus_capacity", "queue": queue, "capacity_pct": int(capacity * 100),
                "load_share": len(union) / len(m), "event_coverage": float(union["feedback_events"].sum() / total_events),
                "gated_pr_coverage": 1.0,
                "high_effort_recall": float(union["high_effort"].sum() / m["high_effort"].sum()),
            })
    sim.append({
        "policy": "gates_only", "queue": "n/a", "capacity_pct": 0,
        "load_share": total_gated / len(m),
        "event_coverage": float(m.loc[gated, "feedback_events"].sum() / total_events),
        "gated_pr_coverage": 1.0,
        "high_effort_recall": float(m.loc[gated, "high_effort"].sum() / m["high_effort"].sum()),
    })
    pd.DataFrame(sim).to_csv(tdir / "dual_control_sim.csv", index=False)
    print("dual_control_sim done", flush=True)

    # ---------- fix 9: paired within-repo inference ----------
    eligible = [rid for rid, sub in m.groupby("repo_id")
                if len(sub) >= 10 and sub["high_effort"].nunique() == 2]
    per_repo_auc = {}
    for rid in eligible:
        sub = m[m["repo_id"] == rid]
        per_repo_auc[rid] = {name: roc_auc_score(sub["high_effort"], sub[col]) for name, col in OOF.items()}
    pr = pd.DataFrame(per_repo_auc).T
    paired_rows = []
    for a, b_ in (("Full model", "Context-only model"), ("Full model", "Size-only model")):
        d = pr[a] - pr[b_]
        stat, p = wilcoxon(d)
        boot = np.array([RNG.choice(d.values, size=len(d), replace=True).mean() for _ in range(B)])
        paired_rows.append({
            "comparison": f"{a} minus {b_}", "n_repos": len(d),
            "mean_diff": float(d.mean()), "median_diff": float(d.median()),
            "wilcoxon_p": float(p),
            "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
        })
    pd.DataFrame(paired_rows).to_csv(tdir / "within_repo_paired.csv", index=False)

    # pooled increments with bootstrap p-values and Holm correction
    y = m["high_effort"].to_numpy()
    comparisons = [
        ("full_minus_size", OOF["Full model"], OOF["Size-only model"]),
        ("full_minus_context", OOF["Full model"], OOF["Context-only model"]),
        ("size_minus_context", OOF["Size-only model"], OOF["Context-only model"]),
    ]
    inc_rows = []
    for name, ca, cb in comparisons:
        def diff_stat(frame, ca=ca, cb=cb):
            yy = frame["high_effort"].to_numpy()
            if np.unique(yy).size < 2:
                return None
            return roc_auc_score(yy, frame[ca]) - roc_auc_score(yy, frame[cb])
        boot = cluster_bootstrap(m, diff_stat)
        point = roc_auc_score(y, m[ca]) - roc_auc_score(y, m[cb])
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        p = max(p, 1.0 / (len(boot) + 1))
        # CIs are published by run_analysis_v2.py (auc_increment_bootstrap.csv);
        # this table carries only the p-values so the artifact has one
        # authoritative interval per comparison.
        inc_rows.append({"comparison": name, "difference": float(point),
                         "bootstrap_p": float(p)})
    order = np.argsort([r["bootstrap_p"] for r in inc_rows])
    mtests = len(inc_rows)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (mtests - rank) * inc_rows[idx]["bootstrap_p"])
        running = max(running, adj)
        inc_rows[idx]["holm_p"] = running
    pd.DataFrame(inc_rows).to_csv(tdir / "pooled_increment_pvalues.csv", index=False)

    # coverage CIs at 20% (global queue)
    cov_rows = []
    for name, col in list(OOF.items()) + [("Reviewability points", "reviewability_points")]:
        def cov_stat(frame, col=col):
            return coverage_at(frame, col, 0.20)
        boot = cluster_bootstrap(m, cov_stat)
        cov_rows.append({"policy": name, "coverage_20": coverage_at(m, col, 0.20),
                         "ci_low": float(np.quantile(boot, 0.025)),
                         "ci_high": float(np.quantile(boot, 0.975))})
    pd.DataFrame(cov_rows).to_csv(tdir / "coverage_ci.csv", index=False)
    print("inference done", flush=True)

    # ---------- r2 audit: per-gate enrichment in the effort queue ----------
    # A queue independent of the gates would select gated PRs at the cohort rate
    # (enrichment 1.0) and therefore miss (1 - capacity) of them. Reporting
    # enrichment per gate shows the selection is systematic and gate-specific.
    # The repository-local queue escalates floor(0.2 n_r) PRs in repository r, so
    # a PR there is selected with probability p_r = floor(0.2 n_r) / n_r (zero
    # below five PRs), not with the pooled load. Its matched null is random
    # selection within each repository at those quotas: a gate with g_r gated PRs
    # in repository r expects sum_r p_r g_r / G of its G gated PRs to be selected.
    # Intervals resample repositories; a separate generator keeps the shared RNG
    # stream, and so every other bootstrap table, unchanged.
    enrich_rows = []
    score = m[OOF["Full model"]]
    rl_n = m.groupby("repo_id").size()
    rl_ids = rl_n.index.to_numpy()
    rl_p = (np.floor(rl_n * 0.20) / rl_n).to_numpy()
    rl_rng = np.random.default_rng(SEED)
    rl_counts = np.stack([np.bincount(rl_rng.integers(0, len(rl_ids), len(rl_ids)), minlength=len(rl_ids))
                          for _ in range(B)]).astype(float)
    for capacity, label in ((0.20, "global"), (None, "per_repo")):
        if label == "global":
            k = int(np.floor(len(m) * 0.20))
            ranked = m.assign(_s=score).sort_values(["_s", "total_changes"], ascending=[False, False],
                                                    kind="mergesort")
            sel = ranked.head(k)
            # Interval: the global queue is re-ranked in each repository resample
            # (whole repositories enter with their resample counts), the top 20%
            # of the resampled cohort is taken, and enrichment is the selected
            # share of the gate's PRs over the realized capacity.
            rank_repo_idx = pd.Index(rl_ids).get_indexer(ranked["repo_id"])
        else:
            parts = []
            for _, sub in m.assign(_s=score).groupby("repo_id", sort=False):
                take = int(np.floor(len(sub) * 0.20))
                if take:
                    parts.append(sub.sort_values(["_s", "total_changes"], ascending=[False, False],
                                                 kind="mergesort").head(take))
            sel = pd.concat(parts) if parts else m.iloc[0:0]
        realized = len(sel) / len(m)
        for name, col in GATES.items():
            base = m[col].astype(bool).mean()
            got = sel[col].astype(bool).mean() if len(sel) else np.nan
            selected_share = float(sel[col].astype(bool).sum() / m[col].astype(bool).sum())
            expected_share, enrichment, ci_low, ci_high = realized, (float(got / base) if base else np.nan), np.nan, np.nan
            if label == "global":
                g_ranked = ranked[col].astype(bool).to_numpy(float)
                boot = []
                for counts_r in rl_counts:
                    w = counts_r[rank_repo_idx]
                    n_boot = w.sum()
                    cum = np.cumsum(w)
                    cut = int(np.searchsorted(cum, np.floor(0.20 * n_boot), side="right"))
                    g_total = float((w * g_ranked).sum())
                    if cut and g_total:
                        boot.append(((w[:cut] * g_ranked[:cut]).sum() / g_total) / (cum[cut - 1] / n_boot))
                boot = np.asarray(boot)
                ci_low, ci_high = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
            if label == "per_repo":
                g_r = m[col].astype(bool).groupby(m["repo_id"]).sum().reindex(rl_ids).to_numpy(float)
                s_r = sel[col].astype(bool).groupby(sel["repo_id"]).sum().reindex(rl_ids, fill_value=0).to_numpy(float)
                expected_share = float((rl_p * g_r).sum() / g_r.sum())
                enrichment = selected_share / expected_share if expected_share else np.nan
                with np.errstate(divide="ignore", invalid="ignore"):
                    boot = (rl_counts @ s_r) / (rl_counts @ (rl_p * g_r))
                boot = boot[np.isfinite(boot)]
                ci_low, ci_high = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
            enrich_rows.append({
                "queue": label, "gate": name, "realized_capacity": realized,
                "independence_null_miss": 1 - expected_share,
                "observed_miss": 1 - selected_share,
                "enrichment": enrichment,
                "realized_selected_share": selected_share, "expected_selected_share": expected_share,
                "enrichment_ci_low": ci_low, "enrichment_ci_high": ci_high,
            })
    pd.DataFrame(enrich_rows).to_csv(tdir / "gate_enrichment.csv", index=False)

    # ---------- r5: matched random baseline for the repository-local queue ----------
    # Random selection within each repository at the same per-repository quotas
    # covers sum_r p_r events_r / total events in expectation. Each local policy's
    # realized coverage is set against that baseline, with a repository-cluster
    # interval on the difference (same resamples as the enrichment intervals).
    rl_events = m.groupby("repo_id")["feedback_events"].sum().reindex(rl_ids).to_numpy(float)
    rl_boot_events = rl_counts @ rl_events
    # The last four policies are a revision-time sensitivity analysis (not
    # prespecified): the nonlinear learner, the count objective, and raw size.
    # They follow the original four so those rows keep their values and order.
    lm_policies = (("Learned reviewability model", OOF["Full model"]),
                   ("Context-only model", OOF["Context-only model"]),
                   ("Reviewability points", "reviewability_points"),
                   ("Size-only model", OOF["Size-only model"]),
                   ("Full model (GBM)", "hgb_full"),
                   ("Full model (Poisson count)", "poisson_full"),
                   ("Context-only (Poisson count)", "poisson_context"),
                   ("Raw size ranking", "total_changes"))
    lm_rows = []
    floor_boot = {}
    for variant, at_least_one in (("floor_20pct", False), ("at_least_one_slot", True)):
        quota = np.floor(rl_n * 0.20).astype(int)
        if at_least_one:
            quota = quota.clip(lower=1)
        p_r = (quota / rl_n).to_numpy()
        matched = float((p_r * rl_events).sum() / rl_events.sum())
        boot_matched = (rl_counts @ (p_r * rl_events)) / rl_boot_events
        for name, col in lm_policies:
            parts = [sub.sort_values([col, "total_changes"], ascending=[False, False], kind="mergesort").head(quota[rid])
                     for rid, sub in m.groupby("repo_id", sort=False) if quota[rid]]
            flagged = pd.concat(parts)
            sel_r = flagged.groupby("repo_id")["feedback_events"].sum().reindex(rl_ids, fill_value=0).to_numpy(float)
            cov = float(sel_r.sum() / rl_events.sum())
            assert np.isclose(cov, coverage_at(m, col, 0.20, per_repo=True, at_least_one=at_least_one))
            boot_cov = (rl_counts @ sel_r) / rl_boot_events
            if not at_least_one:
                floor_boot[name] = boot_cov
            diff = boot_cov - boot_matched
            diff = diff[np.isfinite(diff)]
            lm_rows.append({
                "variant": variant, "policy": name, "load_share": float(quota.sum() / len(m)),
                "matched_random_coverage": matched, "realized_coverage": cov,
                "diff_pp": 100 * (cov - matched),
                "diff_ci_low_pp": 100 * float(np.quantile(diff, 0.025)),
                "diff_ci_high_pp": 100 * float(np.quantile(diff, 0.975)),
            })
    pd.DataFrame(lm_rows).to_csv(tdir / "local_matched_random.csv", index=False)

    # ---------- r5c: local-policy sensitivity (revision-time, not prespecified) ----------
    # floor_20pct only. The local gain is copied from the rows above. The
    # difference from raw-size ranking is paired: both policies are evaluated on
    # the same rl_counts resamples with their per-repository selections held
    # fixed, so no new random numbers are drawn. The global columns rank the whole
    # cohort with the same tie-break, at the local queue's total load (k = sum of
    # the floor quotas) and at the nominal 20%; global_minus_local_pp uses the
    # matched load, so the two queues spend the same number of escalations.
    k_matched = int(np.floor(rl_n * 0.20).astype(int).sum())
    total_events = m["feedback_events"].sum()
    floor_rows = {r["policy"]: r for r in lm_rows if r["variant"] == "floor_20pct"}
    raw_local = floor_rows["Raw size ranking"]["realized_coverage"]
    sens_rows = []
    for name, col in lm_policies:
        row = floor_rows[name]
        vs_raw = floor_boot[name] - floor_boot["Raw size ranking"]
        vs_raw = vs_raw[np.isfinite(vs_raw)]
        ranked = m.sort_values([col, "total_changes"], ascending=[False, False], kind="mergesort")
        global_matched = float(ranked.head(k_matched)["feedback_events"].sum() / total_events)
        sens_rows.append({
            "policy": name, "local_coverage": row["realized_coverage"],
            "local_gain_pp": row["diff_pp"],
            "local_gain_ci_low_pp": row["diff_ci_low_pp"], "local_gain_ci_high_pp": row["diff_ci_high_pp"],
            "diff_vs_raw_size_pp": 100 * (row["realized_coverage"] - raw_local),
            "diff_vs_raw_size_ci_low_pp": 100 * float(np.quantile(vs_raw, 0.025)),
            "diff_vs_raw_size_ci_high_pp": 100 * float(np.quantile(vs_raw, 0.975)),
            "global_coverage_matched_load": global_matched,
            "global_coverage_20pct": coverage_at(m, col, 0.20),
            "global_minus_local_pp": 100 * (global_matched - row["realized_coverage"]),
        })
    pd.DataFrame(sens_rows).to_csv(tdir / "local_policy_sensitivity.csv", index=False)

    # ---------- r2 audit: within-repository results stratified by repository size ----------
    wr = pd.read_csv(tdir / "within_repo_auc.csv")
    piv = wr.pivot(index="repo_id", columns="model", values="roc_auc")
    sizes = m.groupby("repo_id").size().rename("n_prs")
    piv = piv.join(sizes, how="left")
    bands = [(10, 19, "10-19"), (20, 49, "20-49"), (50, 10**9, "50+")]
    strat_rows = []
    from scipy.stats import wilcoxon as _w
    for lo, hi, label in bands:
        sub = piv[(piv["n_prs"] >= lo) & (piv["n_prs"] <= hi)]
        if len(sub) < 5:
            continue
        for a, b_ in (("Learned reviewability model", "Context-only model"),
                      ("Learned reviewability model", "Size-only model")):
            if a in sub.columns and b_ in sub.columns:
                d = (sub[a] - sub[b_]).dropna()
                if len(d) >= 5:
                    strat_rows.append({
                        "band": label, "n_repos": len(d), "comparison": f"{a} minus {b_}",
                        "mean_diff": float(d.mean()), "median_diff": float(d.median()),
                        "wilcoxon_p": float(_w(d).pvalue),
                    })
    pd.DataFrame(strat_rows).to_csv(tdir / "within_repo_by_size.csv", index=False)

    # ---------- fix 10: per-repo decomposition ----------
    sizes = m.groupby("repo_id").size()
    small = sizes[sizes < 5].index
    small_mask = m["repo_id"].isin(small)
    macro = []
    for _, sub in m.groupby("repo_id"):
        take = int(np.floor(len(sub) * 0.20))
        if take == 0 or sub["feedback_events"].sum() == 0:
            continue
        ranked = sub.sort_values([OOF["Full model"], "total_changes"], ascending=[False, False], kind="mergesort")
        macro.append(ranked.head(take)["feedback_events"].sum() / sub["feedback_events"].sum())
    decomp = {
        "repos_lt5": int(len(small)),
        "pr_share_lt5": float(small_mask.mean()),
        "event_share_lt5": float(m.loc[small_mask, "feedback_events"].sum() / m["feedback_events"].sum()),
        "micro_coverage_full_20": coverage_at(m, OOF["Full model"], 0.20, per_repo=True),
        "macro_coverage_full_20": float(np.mean(macro)),
        "at_least_one_coverage_full_20": coverage_at(m, OOF["Full model"], 0.20, per_repo=True, at_least_one=True),
        "at_least_one_load": float(sum(max(1, int(np.floor(len(s) * 0.2))) for _, s in m.groupby("repo_id")) / len(m)),
        "per_repo_context_20": coverage_at(m, OOF["Context-only model"], 0.20, per_repo=True),
        "per_repo_oracle_at_least_one_20": coverage_at(m, "oracle", 0.20, per_repo=True, at_least_one=True),
    }
    pd.DataFrame([decomp]).to_csv(tdir / "per_repo_decomposition.csv", index=False)
    print("decomposition done", flush=True)

    # ---------- fix 7: local refits on the eligible repos ----------
    local_rows = []
    for feat_name, feats in (("size_topology", TOPOLOGY_FEATURES), ("full", REVIEWABILITY_FEATURES)):
        for rid in eligible:
            sub = m[m["repo_id"] == rid]
            yy = sub["high_effort"].to_numpy()
            n_pos, n_neg = int(yy.sum()), int(len(yy) - yy.sum())
            splits = min(5, n_pos, n_neg)
            if splits < 2:
                continue
            X = sub[feats].to_numpy()
            # Feature-matched refit: the transferred models carry agent and language
            # controls, so the local model receives the agent indicators as well.
            # Language is constant within a repository; agent indicators that are
            # constant within this repository are dropped.
            agent_dummies = pd.get_dummies(sub["agent"]).astype(float)
            agent_dummies = agent_dummies.loc[:, agent_dummies.std() > 0]
            if agent_dummies.shape[1]:
                X = np.hstack([X, agent_dummies.to_numpy()])
            oof = np.full(len(sub), np.nan)
            pair_sum, pair_n = 0.0, 0
            cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=SEED)
            try:
                for tr, te in cv.split(X, yy):
                    pipe = Pipeline([("scale", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=2000, solver="liblinear",
                                                                  random_state=SEED))])
                    pipe.fit(X[tr], yy[tr])
                    oof[te] = pipe.predict_proba(X[te])[:, 1]
                    # Score in-fold with pair weights, as for within-agent AUC:
                    # scores from different fold models are never ranked against
                    # each other. The transferred score for a repository already
                    # comes from a single fold model, so the comparison is symmetric.
                    n_pos_te = int(yy[te].sum())
                    pairs = n_pos_te * (len(te) - n_pos_te)
                    if pairs:
                        pair_sum += pairs * roc_auc_score(yy[te], oof[te])
                        pair_n += pairs
                auc_pooled_folds = roc_auc_score(yy, oof)
            except ValueError:
                continue
            if not pair_n:
                continue
            local_rows.append({"feature_set": feat_name, "repo_id": rid, "n": len(sub),
                               "positive_rate": float(yy.mean()), "local_auc": float(pair_sum / pair_n),
                               "local_auc_pooled_folds": float(auc_pooled_folds),
                               "transferred_auc": float(roc_auc_score(yy, sub[OOF["Full model"]]))})
    local = pd.DataFrame(local_rows)
    local.to_csv(tdir / "local_refit.csv", index=False)
    summary = local.groupby("feature_set").agg(
        n_repos=("repo_id", "size"), mean_local=("local_auc", "mean"),
        median_local=("local_auc", "median"), mean_transferred=("transferred_auc", "mean"),
        median_transferred=("transferred_auc", "median")).reset_index()
    summary.to_csv(tdir / "local_refit_summary.csv", index=False)

    # Does the refit penalty shrink with repository size? A deploying team has a
    # large repository, so a null driven by small repositories would not transfer.
    ls_rows = []
    for fs, d in local.groupby("feature_set"):
        d = d.assign(gap=d["local_auc"] - d["transferred_auc"])
        for lo, hi, label in [(10, 19, "10-19"), (20, 49, "20-49"), (50, 10**9, "50+")]:
            sub = d[(d["n"] >= lo) & (d["n"] <= hi)]
            if len(sub) >= 5:
                ls_rows.append({
                    "feature_set": fs, "band": label, "n_repos": len(sub),
                    "mean_local": float(sub["local_auc"].mean()),
                    "mean_transferred": float(sub["transferred_auc"].mean()),
                    "mean_gap": float(sub["gap"].mean()),
                    "wilcoxon_p": float(_w(sub["gap"]).pvalue) if len(sub) >= 6 else np.nan,
                })
        top = d.nlargest(min(40, len(d)), "n")
        ls_rows.append({
            "feature_set": fs, "band": f"top{len(top)}_by_size", "n_repos": len(top),
            "mean_local": float(top["local_auc"].mean()),
            "mean_transferred": float(top["transferred_auc"].mean()),
            "mean_gap": float(top["gap"].mean()),
            "wilcoxon_p": float(_w(top["gap"]).pvalue) if len(top) >= 6 else np.nan,
        })
    pd.DataFrame(ls_rows).to_csv(tdir / "local_refit_by_size.csv", index=False)
    print(summary.to_string(), flush=True)

    # ---------- r5: within-agent AUC restricted to within-repository pairs ----------
    # Within-agent AUC still ranks PRs across repositories. Restricting the pairs
    # to the same repository (pair-weighted over the agent's repositories with
    # both classes; each repository sits inside one fold, so no fold mixing)
    # separates agent-internal repository composition from change content.
    wr_rows = []
    for agent_name, sub in m.groupby("agent"):
        for model_name, col in OOF.items():
            pair_sum, pair_n, n_repos = 0.0, 0, 0
            for _, d in sub.groupby("repo_id"):
                n_pos = int(d["high_effort"].sum())
                pairs = n_pos * (len(d) - n_pos)
                if pairs:
                    pair_sum += pairs * roc_auc_score(d["high_effort"], d[col])
                    pair_n += pairs
                    n_repos += 1
            wr_rows.append({"agent": agent_name, "model": model_name, "n": len(sub),
                            "n_repos_with_both_classes": n_repos,
                            "roc_auc_within_repo": float(pair_sum / pair_n) if pair_n else np.nan})
    pd.DataFrame(wr_rows).to_csv(tdir / "within_agent_within_repo_auc.csv", index=False)
    print("within-agent within-repository AUC done", flush=True)

    # subset-208 selection stats
    elig_mask = m["repo_id"].isin(eligible)
    subset_summary = {
        "n_repos": len(eligible),
        "pr_share": float(elig_mask.mean()),
        "event_share": float(m.loc[elig_mask, "feedback_events"].sum() / m["feedback_events"].sum()),
        "positive_rate": float(m.loc[elig_mask, "high_effort"].mean()),
        "top_agent": m.loc[elig_mask, "agent"].mode().iat[0],
        "top_agent_share": float((m.loc[elig_mask, "agent"] == m.loc[elig_mask, "agent"].mode().iat[0]).mean()),
    }
    pd.DataFrame([subset_summary]).to_csv(tdir / "within_repo_subset_summary.csv", index=False)
    print("local refits done", flush=True)

    # ---------- fixes 11 and 12: need feature recompute over all PRs ----------
    prs = pd.read_parquet(args.data_dir / "pull_request.parquet")
    prs["created_at"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    prs["merged_at"] = pd.to_datetime(prs["merged_at"], utc=True, errors="coerce")
    prs["instant_merge"] = prs["merged_at"].notna() & (
        (prs["merged_at"] - prs["created_at"]).dt.total_seconds() < 60
    )
    opening_details, _ = select_opening_commits(args.data_dir)
    feats_all = aggregate_change_features(opening_details)
    joined = prs[["id", "instant_merge", "state"]].merge(feats_all, left_on="id", right_on="pr_id", how="inner")

    instant = joined[joined["instant_merge"]]
    ir = {"n_instant_with_features": len(instant),
          "gate_rate_instant": float(instant["hard_gate"].mean()),
          "gate_rate_cohort": float(m["hard_gate"].mean())}
    for g, col in GATES.items():
        if col in instant.columns:
            ir[f"{g}_instant"] = float(instant[col].astype(bool).mean())
    pd.DataFrame([ir]).to_csv(tdir / "instant_merge_gates.csv", index=False)

    cohort_adds = m[["id", "feedback_events", "high_effort", "total_changes"]].merge(
        joined[["id", "additions"]], on="id", how="left")
    flag = cohort_adds["additions"] > 500
    minh_rows = [{
        "policy": "additions_gt_500_flag", "flag_share": float(flag.mean()),
        "event_coverage": float(cohort_adds.loc[flag, "feedback_events"].sum() / cohort_adds["feedback_events"].sum()),
        "high_effort_recall": float(cohort_adds.loc[flag, "high_effort"].sum() / cohort_adds["high_effort"].sum()),
    }, {
        "policy": "raw_size_global_20",
        "flag_share": 0.20,
        "event_coverage": coverage_at(m.assign(_raw=m["total_changes"]), "_raw", 0.20),
        "high_effort_recall": np.nan,
    }]
    pd.DataFrame(minh_rows).to_csv(tdir / "minh_baselines.csv", index=False)

    # ---------- external review (2026-08-17): outcome thresholds, decompositions, equivalence, repo-adjusted gates ----------
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from run_analysis_v2 import out_of_fold_predictions, SIZE_FEATURES, SEED as _SEED
    thr_rows = []
    for k in (1, 2, 3, 5):
        m[f"he{k}"] = (m["feedback_events"] >= k).astype(int)
        for name, feats in (("Context-only model", []), ("Size-only model", SIZE_FEATURES),
                            ("Learned reviewability model", REVIEWABILITY_FEATURES)):
            p = out_of_fold_predictions(m, feats, f"he{k}")
            thr_rows.append({"threshold": f">={k} events", "model": name,
                             "positive_rate": float(m[f"he{k}"].mean()),
                             "roc_auc": float(roc_auc_score(m[f"he{k}"], p))})
    pd.DataFrame(thr_rows).to_csv(tdir / "outcome_thresholds.csv", index=False)

    def oof_custom(frame, num, cats, target="high_effort"):
        y = frame[target].to_numpy(); g = frame["repo_id"].to_numpy(); X = frame[num + cats]
        pred = np.full(len(frame), np.nan)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=_SEED).split(X, y, g):
            tf = []
            if num: tf.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num))
            if cats: tf.append(("c", OneHotEncoder(handle_unknown="ignore"), cats))
            pipe = Pipeline([("p", ColumnTransformer(tf)),
                             ("m", LogisticRegression(max_iter=3000, solver="liblinear", random_state=_SEED))])
            pipe.fit(X.iloc[tr], y[tr]); pred[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        return pred
    dec_rows = []
    for name, num, cats in (("Agent-only", [], ["agent"]), ("Language-only", [], ["language"]),
                            ("Change features only", REVIEWABILITY_FEATURES, [])):
        p = oof_custom(m, num, cats); mm = m.assign(_p=p)
        wr = [roc_auc_score(s["high_effort"], s["_p"]) for _, s in mm.groupby("repo_id")
              if len(s) >= 10 and s["high_effort"].nunique() == 2]
        dec_rows.append({"model": name, "roc_auc": float(roc_auc_score(m["high_effort"], p)),
                         "within_repo_mean": float(np.mean(wr)), "within_repo_median": float(np.median(wr)), "within_repo_n": len(wr)})
    pd.DataFrame(dec_rows).to_csv(tdir / "decomposition_models.csv", index=False)

    y = m["high_effort"].to_numpy(); a = m[OOF["Full model"]].to_numpy(); b = m[OOF["Context-only model"]].to_numpy()
    groups = m["repo_id"].to_numpy(); uniq = np.unique(groups); index_of = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(B):
        s = np.concatenate([index_of[g] for g in RNG.choice(uniq, len(uniq), replace=True)])
        if np.unique(y[s]).size == 2: diffs.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    lo, hi = np.percentile(diffs, [5, 95])
    pd.DataFrame([{"comparison": "full minus context", "ci90_low": lo, "ci90_high": hi,
                   "equivalent_within_0p01": bool(lo > -0.01 and hi < 0.01),
                   "equivalent_within_0p02": bool(lo > -0.02 and hi < 0.02)}]).to_csv(tdir / "equivalence_tost.csv", index=False)

    import statsmodels.api as sm
    gr = []
    for rid, sub in m.groupby("repo_id"):
        g_ = sub[sub["hard_gate"] == 1]; u_ = sub[sub["hard_gate"] == 0]
        if len(g_) >= 3 and len(u_) >= 3: gr.append(g_["high_effort"].mean() - u_["high_effort"].mean())
    gr = pd.Series(gr)
    mm = m[["repo_id", "agent", "hard_gate", "high_effort"]].copy()
    mm["he"] = mm["high_effort"].astype(float); mm["g"] = mm["hard_gate"].astype(float)
    # Repository fixed effects by the within transformation: every regressor,
    # including the agent indicators, is demeaned within repository (equivalent
    # to explicit repository dummies); cluster-robust by repository.
    agent_dummies = pd.get_dummies(mm["agent"], drop_first=True).astype(float)
    agent_dummies.columns = [f"agent_{c}" for c in agent_dummies.columns]
    X = pd.concat([mm[["g"]], agent_dummies], axis=1)
    X_within = X - X.groupby(mm["repo_id"]).transform("mean")
    y_within = mm["he"] - mm.groupby("repo_id")["he"].transform("mean")
    fe = sm.OLS(y_within.to_numpy(), X_within.to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": mm["repo_id"].to_numpy()})
    fe_point = float(fe.params[0]); lo_fe, hi_fe = fe.conf_int()[0]
    pd.DataFrame([{"estimator": "within-repository contrast (>=3 gated and >=3 ungated)", "n_repos": len(gr),
                   "mean_diff": float(gr.mean()), "median_diff": float(gr.median()), "wilcoxon_p": float(wilcoxon(gr).pvalue)},
                  {"estimator": "repository fixed effects + agent, cluster-robust", "n_repos": int(mm["repo_id"].nunique()),
                   "mean_diff": fe_point, "ci_low": float(lo_fe), "ci_high": float(hi_fe)}]
                 ).to_csv(tdir / "gate_repo_adjusted.csv", index=False)
    print("external-review robustness done", flush=True)

    # ---------- r5d, post hoc (not prespecified): fixed-cohort snapshot contrast ----------
    # The cohort, the high_effort outcome and the five-gate taxonomy stay fixed;
    # only the commit the gates are read from changes. "first_listed" is listing
    # position 0 in pr_commits, which a naive first-commit rule would take;
    # "repaired" is the matrix's own checkpoint, the first non-empty listed commit
    # (opening_commit_order). The repaired flags are recomputed from those rows and
    # must match the matrix exactly, so both snapshots go through the same code.
    # Rows keep their sha, so aggregate_change_features applies the pipeline's
    # duplicate rule (largest row per commit and file). Runs last and draws no
    # random numbers, so no earlier table can change.
    snap_commits = pd.read_parquet(args.data_dir / "pr_commits.parquet", columns=["pr_id", "sha"])
    snap_commits["commit_order"] = snap_commits.groupby("pr_id", sort=False).cumcount()
    snap_details = pd.read_parquet(
        args.data_dir / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "status", "additions", "deletions"],
    )
    snap_gates = list(GATES.values())

    def snapshot_features(orders):
        shas = snap_commits.merge(orders, on=["pr_id", "commit_order"], how="inner")[["pr_id", "sha"]]
        rows = snap_details.merge(shas, on=["pr_id", "sha"], how="inner")
        feats = aggregate_change_features(rows).set_index("pr_id")
        # A PR whose chosen commit has no file rows is an empty, ungated snapshot.
        return (feats[snap_gates].reindex(m["id"], fill_value=0).astype(bool),
                feats["total_changes"].reindex(m["id"], fill_value=0))

    first_flags, first_total = snapshot_features(pd.DataFrame({"pr_id": m["id"].to_numpy(), "commit_order": 0}))
    repaired_flags, _ = snapshot_features(pd.DataFrame({"pr_id": m["id"].to_numpy(),
                                                         "commit_order": m["opening_commit_order"].to_numpy()}))
    snap_mismatches = (repaired_flags.to_numpy() != m[snap_gates].astype(bool).to_numpy()).sum(axis=0)
    assert not snap_mismatches.any(), f"repaired snapshot flags disagree with the matrix: {dict(zip(snap_gates, snap_mismatches))}"

    snap_he = m["high_effort"].to_numpy().astype(bool)
    first_gate = first_flags["hard_gate"].to_numpy()
    repaired_gate = repaired_flags["hard_gate"].to_numpy()
    snap_strata = [("pooled", np.ones(len(m), dtype=bool))] + [
        (agent_name, (m["agent"] == agent_name).to_numpy()) for agent_name in sorted(m["agent"].unique())]
    contrast_rows = []
    for snapshot, gate_vec in (("first_listed", first_gate), ("repaired", repaired_gate)):
        for stratum, in_stratum in snap_strata:
            g_he, u_he = snap_he[in_stratum & gate_vec], snap_he[in_stratum & ~gate_vec]
            rate_g = float(g_he.mean()) if len(g_he) else np.nan
            rate_u = float(u_he.mean()) if len(u_he) else np.nan
            contrast_rows.append({
                "snapshot": snapshot, "stratum": stratum, "n_gated": len(g_he), "n_ungated": len(u_he),
                "high_effort_rate_gated": rate_g, "high_effort_rate_ungated": rate_u,
                "difference_pp": 100 * (rate_g - rate_u),
            })
    pd.DataFrame(contrast_rows).to_csv(tdir / "snapshot_contrast.csv", index=False)

    # Which PRs change gate status between the two snapshots, and how many
    # high-effort PRs sit in empty first-listed snapshots (zero added plus
    # deleted lines). An empty snapshot can still list files, so a path-based
    # gate can still fire on it.
    transition_rows = []
    for stratum, in_stratum in snap_strata:
        for group, moved in (("ungated_to_gated", ~first_gate & repaired_gate),
                             ("gated_to_ungated", first_gate & ~repaired_gate)):
            transition_rows.append({"stratum": stratum, "group": group, "n_prs": int((in_stratum & moved).sum()),
                                    "n_high_effort": int(snap_he[in_stratum & moved].sum())})
    empty_first = first_total.to_numpy() == 0
    transition_rows.append({"stratum": "pooled", "group": "empty_first_listed", "n_prs": int(empty_first.sum()),
                            "n_high_effort": int(snap_he[empty_first].sum())})
    transition_rows.append({"stratum": "pooled", "group": "all_prs", "n_prs": len(m),
                            "n_high_effort": int(snap_he.sum())})
    pd.DataFrame(transition_rows).to_csv(tdir / "snapshot_contrast_transitions.csv", index=False)
    print("post hoc snapshot contrast done", flush=True)

    print("all revision addenda done", flush=True)


if __name__ == "__main__":
    main()
