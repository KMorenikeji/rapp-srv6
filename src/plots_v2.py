"""
Figures and tables for the v2 improvements (RAPP+). Reads results/raw/runs_v2.csv,
load_sweep.csv and capacity_bound.csv; writes figures 17-22 and v2 tables.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from .failures import SCENARIOS
from .plots import boot_ci, SCN, COL, LABEL, FIG, TAB, grouped_bar

INFEAS = [7, 8, 10, 13]          # links whose loss no routing over the candidate lists can absorb (N-1 LP)
LABEL.update({"FRR-PS": "FRR + predictive pre-scaling", "FRR-prio": "FRR + tenant priority",
              "L2-prio": "Reactive L2 + tenant priority", "RAPP+WS": "RAPP + warm standby",
              "RAPP+": "RAPP+ (warm standby + priority)", "RAPP+N1": "RAPP+ with N-1 MPC term"})
COL.update({"FRR-PS": "#64b5cd", "FRR-prio": "#2a4d7f", "L2-prio": "#2f6b3c", "RAPP+WS": "#e07b39",
            "RAPP+": "#7a1f2b", "RAPP+N1": "#b07aa1"})
FAIL = SCENARIOS[:4]


def load():
    d = pd.read_csv("results/raw/runs_v2.csv")
    d["feasible"] = ~d.ev_link.isin(INFEAS)
    b = pd.read_csv("results/raw/capacity_bound.csv")
    d = d.merge(b, on=["scenario", "seed"], how="left")
    d["cong_incl_bg"] = d.lostGb_link_overflow + d.bg_lostGb_window
    return d


def fig17_main(d):
    grouped_bar(d, "loss_window", ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+WS", "RAPP+"],
                "17_v2_packet_loss_event_window.png", "Packet loss in event window (%)",
                title="Improved controller vs. baselines (mean, 95% bootstrap CI, 30 paired seeds)")


def fig18_feasibility(d):
    ms = ["FRR-PS", "L2", "RAPP", "RAPP+WS", "RAPP+"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, feas, ttl in zip(axes, [True, False], ["Links with N-1 headroom (5 links)",
                                                   "Links without N-1 headroom (4 links)"]):
        x = np.arange(4); w = 0.8 / len(ms)
        for j, m in enumerate(ms):
            mu, lo, hi = [], [], []
            for sc in FAIL:
                v = d[(d.scenario == sc) & (d.method == m) & (d.feasible == feas)].loss_window * 100
                a, l, h = boot_ci(v); mu.append(a); lo.append(a - l); hi.append(h - a)
            ax.bar(x + (j - (len(ms) - 1) / 2) * w, mu, w, yerr=[lo, hi], capsize=2, color=COL[m],
                   label=LABEL[m], error_kw=dict(lw=0.8))
        ax.set_xticks(x); ax.set_xticklabels([SCN[s] for s in FAIL], fontsize=8)
        ax.set_yscale("log"); ax.set_title(ttl)
    axes[0].set_ylabel("Event-window loss (%)")
    axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Where the remaining loss is: split by whether the failed link has N-1 headroom", y=1.03)
    fig.savefig(f"{FIG}/18_v2_loss_by_feasibility.png"); plt.close(fig)


def fig19_bound(d):
    """Congestion loss (tenant + background, Gb) on infeasible-link events vs. the LP capacity bound."""
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
    sc_list = ["S1_degrade_cut", "S3_sudden_cut", "S4_flapping"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(sc_list)); w = 0.8 / (len(ms) + 1)
    for j, m in enumerate(ms + ["bound"]):
        mu, lo, hi = [], [], []
        for sc in sc_list:
            sub = d[(d.scenario == sc) & (d.method == "RAPP") & (~d.feasible)] if m == "bound" else \
                d[(d.scenario == sc) & (d.method == m) & (~d.feasible)]
            v = sub.bound_overflowGb if m == "bound" else sub.cong_incl_bg
            a, l, h = boot_ci(v); mu.append(a); lo.append(a - l); hi.append(h - a)
        ax.bar(x + (j - len(ms) / 2) * w, mu, w, yerr=[lo, hi], capsize=2,
               color="white" if m == "bound" else COL[m], edgecolor="black" if m == "bound" else None,
               hatch="//" if m == "bound" else None,
               label="Unavoidable loss, LP oracle estimate (1 s steps)" if m == "bound" else LABEL[m], error_kw=dict(lw=0.8))
    ax.set_xticks(x); ax.set_xticklabels([SCN[s] for s in sc_list])
    ax.set_ylabel("Congestion loss incl. background (Gb)")
    ax.set_title("Failures of links without N-1 headroom: congestion loss vs. the estimated unavoidable loss")
    ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(f"{FIG}/19_v2_gap_to_capacity_bound.png"); plt.close(fig)


def fig20_priority(d):
    ms = ["FRR", "FRR-prio", "L2-prio", "RAPP", "RAPP+"]
    sub = d[(d.scenario.isin(FAIL)) & (~d.feasible)]
    metrics = [("loss_window_A", "Tenant A (critical) loss (%)", 100),
               ("loss_window", "All-tenant loss (%)", 100),
               ("bg_lostGb_window", "Background traffic lost (Gb)", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (met, yl, sc_) in zip(axes, metrics):
        for j, m in enumerate(ms):
            a, l, h = boot_ci(sub[sub.method == m][met] * sc_)
            ax.bar(j, a, 0.7, yerr=[[a - l], [h - a]], capsize=3, color=COL[m])
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([LABEL[m] for m in ms], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(yl)
    fig.suptitle("Tenant priority on unavoidable-congestion events (links without N-1 headroom, S1-S4 pooled)", y=1.03)
    fig.savefig(f"{FIG}/20_v2_priority_effect.png"); plt.close(fig)


def fig21_overhead(d):
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+WS", "RAPP+", "RAPP+N1"]
    s5 = d[d.scenario == "S5_failure_free"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (met, yl) in zip(axes, [("replica_seconds", "Replica-seconds (failure-free run)"),
                                    ("churn_Gb", "Traffic moved, churn (Gb)"),
                                    ("p95_delay_A", "Tenant A p95 delay (ms)")]):
        for j, m in enumerate(ms):
            a, l, h = boot_ci(s5[s5.method == m][met])
            ax.bar(j, a, 0.7, yerr=[[a - l], [h - a]], capsize=3, color=COL[m])
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([LABEL[m] for m in ms], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(yl)
        if met == "replica_seconds":
            ax.set_ylim(s5.replica_seconds.min() * 0.9, s5.replica_seconds.max() * 1.03)
        if met == "p95_delay_A":
            ax.set_ylim(s5.p95_delay_A.min() * 0.9, s5.p95_delay_A.max() * 1.05)
    fig.suptitle("Cost of the improvements in normal (failure-free) operation", y=1.03)
    fig.savefig(f"{FIG}/21_v2_overhead.png"); plt.close(fig)


def fig22_load(ls):
    ms = ["FRR", "L2", "RAPP", "RAPP-noTight", "RAPP+"]
    LABEL.setdefault("RAPP-noTight", "RAPP w/o chance tightening")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, sc in zip(axes, ["S1_degrade_cut", "S3_sudden_cut"]):
        for m in ms:
            mu, lo, hi = [], [], []
            loads = sorted(ls.load.unique())
            for L in loads:
                a, l, h = boot_ci(ls[(ls.scenario == sc) & (ls.method == m) & (ls.load == L)].loss_window * 100)
                mu.append(a); lo.append(a - l); hi.append(h - a)
            ax.errorbar(np.array(loads) * 100, mu, yerr=[lo, hi], marker="o", capsize=3, color=COL[m], label=LABEL[m])
        ax.set_yscale("log"); ax.set_title(SCN[sc]); ax.set_xlabel("Tenant demand (% of nominal)")
        ax.set_xticks([100, 115, 130])
    axes[0].set_ylabel("Event-window loss (%)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Sensitivity to offered load (15 paired seeds per point)", y=1.03)
    fig.savefig(f"{FIG}/22_v2_load_sweep.png"); plt.close(fig)


def tables(d, ls):
    cols = ["loss_window", "loss_window_A", "wloss_window", "lostGb_window", "bg_lostGb_window",
            "lostGb_vnf_overflow", "lostGb_link_overflow", "replica_seconds", "churn_Gb", "p95_delay_A",
            "sla_viol_A", "solve_ms_mean"]
    d.groupby(["scenario", "method"])[cols].mean().round(5).to_csv(f"{TAB}/v2_summary_by_scenario_method.csv")
    d.groupby(["scenario", "feasible", "method"])[cols].mean().round(5).to_csv(f"{TAB}/v2_summary_by_feasibility.csv")
    rows = []
    for sc in SCENARIOS:
        a = d[(d.scenario == sc) & (d.method == "RAPP+")].set_index("seed")
        for m in ["FRR", "FRR-PS", "FRR-prio", "L2", "L2-prio", "RAPP", "RAPP+WS", "RAPP+N1"]:
            b = d[(d.scenario == sc) & (d.method == m)].set_index("seed").loc[a.index]
            for met in ("loss_window", "wloss_window", "loss_window_A"):
                diff = b[met] - a[met]
                try:
                    p = wilcoxon(a[met], b[met]).pvalue if (diff != 0).any() else 1.0
                except ValueError:
                    p = 1.0
                rows.append(dict(scenario=sc, baseline=m, metric=met, rapp_plus=a[met].mean(), other=b[met].mean(),
                                 rel_reduction_pct=100 * (1 - a[met].mean() / b[met].mean()) if b[met].mean() > 0 else np.nan,
                                 rapp_plus_better_seeds=int((diff > 0).sum()), ties=int((diff == 0).sum()), wilcoxon_p=p))
    pd.DataFrame(rows).round(5).to_csv(f"{TAB}/v2_paired_wilcoxon_rapp_plus.csv", index=False)
    # pooled single-number reductions over the four failure scenarios
    pool = []
    f = d[d.scenario.isin(FAIL)]
    for m in ["OSPF", "FRR", "THR", "FRR-PS", "L2", "RAPP", "RAPP+"]:
        for ref in ["RAPP", "RAPP+"]:
            if m == ref:
                continue
            mb = f[f.method == m].groupby("scenario").loss_window.mean().mean()
            mr = f[f.method == ref].groupby("scenario").loss_window.mean().mean()
            # bootstrap over seeds (paired)
            rng = np.random.default_rng(0); reds = []
            piv_b = f[f.method == m].pivot(index="seed", columns="scenario", values="loss_window")
            piv_r = f[f.method == ref].pivot(index="seed", columns="scenario", values="loss_window")
            for _ in range(2000):
                idx = {sc: rng.integers(0, 30, 30) for sc in FAIL}
                bb = np.mean([piv_b[sc].dropna().values[idx[sc]].mean() for sc in FAIL])
                rr = np.mean([piv_r[sc].dropna().values[idx[sc]].mean() for sc in FAIL])
                reds.append(1 - rr / bb)
            pool.append(dict(controller=ref, baseline=m, baseline_mean_loss_pct=100 * mb,
                             controller_mean_loss_pct=100 * mr, pooled_reduction_pct=100 * (1 - mr / mb),
                             ci95_lo=100 * np.percentile(reds, 2.5), ci95_hi=100 * np.percentile(reds, 97.5)))
    pd.DataFrame(pool).round(2).to_csv(f"{TAB}/v2_pooled_reduction.csv", index=False)
    # gap to capacity bound on infeasible-link events
    g = d[(~d.feasible) & d.scenario.isin(FAIL)].groupby(["scenario", "method"])[["cong_incl_bg", "bound_overflowGb"]].mean()
    g["gap_Gb"] = g.cong_incl_bg - g.bound_overflowGb
    g["ratio_to_bound"] = g.cong_incl_bg / g.bound_overflowGb
    g.round(3).to_csv(f"{TAB}/v2_gap_to_capacity_bound.csv")
    ls.groupby(["scenario", "load", "method"])[["loss_window", "loss_window_A", "replica_seconds"]].mean().round(5) \
        .to_csv(f"{TAB}/v2_load_sweep.csv")


def main():
    d = load()
    ls = pd.read_csv("results/raw/load_sweep.csv")
    fig17_main(d); fig18_feasibility(d); fig19_bound(d); fig20_priority(d); fig21_overhead(d); fig22_load(ls)
    tables(d, ls)
    print("v2 figures and tables written")


if __name__ == "__main__":
    main()


def fig23_pod_start():
    """Loss vs. container start-up time (results/raw/pod_start_sweep.csv)."""
    ps = pd.read_csv("results/raw/pod_start_sweep.csv")
    order = ["(3.0, 8.0)", "(1.0, 2.0)", "(0.2, 0.5)", "(0.05, 0.1)"]
    xl = ["3-8 s\n(today, image cached)", "1-2 s", "0.2-0.5 s\n(snapshot / paused)", "0.05-0.1 s\n(near-instant)"]
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+WS"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, sc in zip(axes, ["S1_degrade_cut", "S3_sudden_cut"]):
        for m in ms:
            mu, lo, hi = [], [], []
            for o in order:
                a, l, h = boot_ci(ps[(ps.scenario == sc) & (ps.method == m) & (ps.pod_start == o)].loss_window * 100)
                mu.append(a); lo.append(a - l); hi.append(h - a)
            ax.errorbar(range(4), mu, yerr=[lo, hi], marker="o", capsize=3, color=COL[m], label=LABEL[m])
        ax.set_xticks(range(4)); ax.set_xticklabels(xl, fontsize=8)
        ax.set_yscale("log"); ax.set_title(SCN[sc]); ax.set_xlabel("Container start-up time")
    axes[0].set_ylabel("Event-window loss (%)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("What if containers started faster? (15 paired seeds per point)", y=1.03)
    fig.savefig(f"{FIG}/23_v2_pod_start_sweep.png"); plt.close(fig)
    t = ps.copy(); t["feasible"] = ~t.ev_link.isin(INFEAS)
    t.groupby(["scenario", "feasible", "pod_start", "method"])[["loss_window", "loss_window_A", "lostGb_vnf_overflow",
                                                               "replica_seconds"]].mean().round(5) \
        .to_csv(f"{TAB}/v2_pod_start_sweep.csv")


def fig24_causes_v2():
    d = pd.read_csv("results/raw/runs_v2.csv")
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
    causes = [("lostGb_down", "Blackhole on dead link", "#333333"), ("lostGb_per", "Packet errors on degrading link", "#e1812c"),
              ("lostGb_link_overflow", "Link buffer overflow (congestion)", "#3a75af"),
              ("lostGb_vnf_overflow", "Network-function pool overflow (pods not ready)", "#c03d3e")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, sc in zip(axes, SCENARIOS[:4]):
        bottom = np.zeros(len(ms))
        for col, lab, c in causes:
            v = np.array([d[(d.scenario == sc) & (d.method == m)][col].mean() for m in ms])
            ax.bar(range(len(ms)), v, bottom=bottom, color=c, label=lab, width=0.7); bottom += v
        ax.set_xticks(range(len(ms))); ax.set_xticklabels(["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"], fontsize=8)
        ax.set_title(SCN[sc], fontsize=10)
    axes[0].set_ylabel("Lost traffic in event window (Gb)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(f"{FIG}/24_v2_loss_by_cause.png"); plt.close(fig)
