"""
Figures and statistics for the RAPP experiment. Reads results/raw/*.csv / *.npz,
writes PNG figures to results/figures and tables to results/tables.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve, precision_recall_curve
from . import config as C
from .failures import SCENARIOS
from .predictor import FEATURES
from .topology import LINKS

FIG = "results/figures"
TAB = "results/tables"
MAIN = ["OSPF", "FRR", "THR", "L2", "RAPP"]
ABL = ["RAPP", "RAPP-noPred", "RAPP-noK8s", "RAPP-noTight", "RAPP-noDU", "RAPP-oracle"]
LABEL = {"OSPF": "OSPF reconvergence", "FRR": "BFD + TI-LFA FRR", "THR": "Threshold proactive (AI-MRCE-like)",
         "L2": "Reactive L2 split", "RAPP": "RAPP (proposed)", "RAPP-noPred": "RAPP w/o predictor",
         "RAPP-noK8s": "RAPP w/o K8s pre-scaling", "RAPP-noTight": "RAPP w/o chance tightening",
         "RAPP-noDU": "RAPP w/o Δu penalty", "RAPP-oracle": "RAPP with perfect predictor"}
COL = {"OSPF": "#8c8c8c", "FRR": "#4c72b0", "THR": "#dd8452", "L2": "#55a868", "RAPP": "#c44e52",
       "RAPP-noPred": "#e7a1a3", "RAPP-noK8s": "#8172b3", "RAPP-noTight": "#937860",
       "RAPP-noDU": "#da8bc3", "RAPP-oracle": "#ccb974"}
SCN = {"S1_degrade_cut": "S1 degradation→cut", "S2_brownout": "S2 brownout (no cut)",
       "S3_sudden_cut": "S3 sudden cut", "S4_flapping": "S4 flapping link", "S5_failure_free": "S5 failure-free"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def grouped_bar(df, metric, methods, fname, ylabel, scale=100.0, log=True, scenarios=SCENARIOS, title=None):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(methods)
    x = np.arange(len(scenarios))
    for j, m in enumerate(methods):
        means, lo, hi = [], [], []
        for sc in scenarios:
            v = df[(df.scenario == sc) & (df.method == m)][metric] * scale
            mu, l, h = boot_ci(v)
            means.append(mu); lo.append(mu - l); hi.append(h - mu)
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, means, w, yerr=[lo, hi], capsize=2,
               color=COL[m], label=LABEL[m], error_kw=dict(lw=0.8))
    ax.set_xticks(x); ax.set_xticklabels([SCN[s] for s in scenarios])
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(f"{FIG}/{fname}"); plt.close(fig)


def fig_loss(df):
    grouped_bar(df, "loss_window", MAIN, "01_packet_loss_event_window.png",
                "Packet loss in event window (%)",
                title="Packet loss during the failure event (mean, 95% bootstrap CI, 30 seeds)")
    grouped_bar(df, "loss_total", MAIN, "02_packet_loss_whole_run.png", "Packet loss, whole run (%)",
                title="Packet loss over the whole 300 s run")


def fig_tenant(df):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, sc in zip(axes, SCENARIOS[:4]):
        x = np.arange(3); w = 0.8 / len(MAIN)
        for j, m in enumerate(MAIN):
            mu = [df[(df.scenario == sc) & (df.method == m)][f"loss_window_{t}"].mean() * 100 for t in C.TENANTS]
            ax.bar(x + (j - 2) * w, mu, w, color=COL[m], label=LABEL[m])
        ax.set_xticks(x); ax.set_xticklabels(["A (critical)", "B (standard)", "C (best effort)"], fontsize=8)
        ax.set_yscale("log"); ax.set_title(SCN[sc])
    axes[0].set_ylabel("Event-window loss (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Per-tenant packet loss (mean over 30 seeds)", y=1.04)
    fig.savefig(f"{FIG}/03_loss_per_tenant.png"); plt.close(fig)


def fig_causes(df):
    causes = ["down", "per", "link_overflow", "vnf_overflow"]
    names = ["Blackhole on dead link (before detection)", "Packet errors on degrading link",
             "Link buffer overflow (congestion)", "VNF pool overflow (pods not ready)"]
    cols = ["#333333", "#e1812c", "#3a75af", "#c03d3e"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, sc in zip(axes, SCENARIOS[:4]):
        bottom = np.zeros(len(MAIN))
        for c, n, cl in zip(causes, names, cols):
            v = np.array([df[(df.scenario == sc) & (df.method == m)][f"lostGb_{c}"].mean() for m in MAIN])
            ax.bar(range(len(MAIN)), v, bottom=bottom, color=cl, label=n)
            bottom += v
        ax.set_xticks(range(len(MAIN))); ax.set_xticklabels(MAIN, rotation=30, fontsize=8)
        ax.set_title(SCN[sc])
    axes[0].set_ylabel("Lost traffic in event window (Gb)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Where the packets are lost (mean over 30 seeds)", y=1.04)
    fig.savefig(f"{FIG}/04_loss_by_cause.png"); plt.close(fig)


def fig_delay_sla(df):
    grouped_bar(df, "p95_delay_A", MAIN, "05_p95_delay_tenantA.png", "p95 end-to-end delay, tenant A (ms)",
                scale=1.0, log=False, title="Tail latency of the critical tenant during the event")
    grouped_bar(df, "sla_viol_A", MAIN, "06_sla_violation_tenantA.png",
                "Time in SLA violation, tenant A (%)", scale=100.0, log=False,
                title="Share of 1 s intervals where tenant A had loss > 1 % or delay > 40 ms")


def fig_cost(df):
    s5 = df[df.scenario == "S5_failure_free"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, met, lab in zip(axes, ["churn_Gb", "offprimary_Gb", "replica_seconds"],
                            ["Rerouted traffic (sum of Gbps moved)", "Traffic sent off the primary path (Gb)",
                             "VNF replica-seconds"]):
        mu = []; err = []
        for m in MAIN:
            a, l, h = boot_ci(s5[s5.method == m][met]); mu.append(a); err.append([a - l, h - a])
        ax.bar(range(len(MAIN)), mu, yerr=np.array(err).T, color=[COL[m] for m in MAIN], capsize=3)
        ax.set_xticks(range(len(MAIN))); ax.set_xticklabels(MAIN, rotation=30, fontsize=8); ax.set_title(lab, fontsize=9)
    fig.suptitle("Cost of being proactive when nothing fails (S5, 30 seeds)", y=1.04)
    fig.savefig(f"{FIG}/07_failure_free_overhead.png"); plt.close(fig)
    # trade-off: loss vs churn over failure scenarios
    fig, ax = plt.subplots(figsize=(6, 4.2))
    sub = df[df.scenario.isin(SCENARIOS[:4])]
    for m in MAIN + ["RAPP-noDU"]:
        d = sub[sub.method == m]
        ax.scatter(d.churn_Gb.mean(), d.loss_window.mean() * 100, s=80, color=COL[m], label=LABEL[m])
    ax.set_xlabel("Rerouted traffic per run (sum of Gbps moved)"); ax.set_ylabel("Event-window loss (%)")
    ax.set_yscale("log"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Protection vs reconfiguration churn (S1-S4)")
    fig.savefig(f"{FIG}/08_tradeoff_loss_vs_churn.png"); plt.close(fig)


def fig_ablation(df):
    grouped_bar(df, "loss_window", ABL, "09_ablation_loss.png", "Event-window loss (%)",
                title="Ablation: contribution of each RAPP component")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    sub = df[df.scenario.isin(SCENARIOS[:4])]
    for ax, met, lab in zip(axes, ["churn_Gb", "replica_seconds"], ["Rerouted traffic (sum of Gbps moved)", "VNF replica-seconds"]):
        mu = [sub[sub.method == m][met].mean() for m in ABL]
        ax.bar(range(len(ABL)), mu, color=[COL[m] for m in ABL])
        ax.set_xticks(range(len(ABL))); ax.set_xticklabels([m.replace("RAPP-", "") for m in ABL], rotation=20, fontsize=8)
        ax.set_title(lab, fontsize=9)
    fig.suptitle("Ablation side effects (S1-S4)", y=1.04)
    fig.savefig(f"{FIG}/10_ablation_side_effects.png"); plt.close(fig)


def fig_timeline(prefix="results/raw/ts_S1_degrade_cut", out="11_timeline_example_S1.png", label="S1"):
    path = lambda m: f"{prefix}_{m}.npz"
    if not os.path.exists(path("RAPP")):
        return
    D = {m: np.load(path(m), allow_pickle=True) for m in MAIN if os.path.exists(path(m))}
    r = D["RAPP"]
    onset, cut, end, link = r["events"]
    link = int(link)
    t = np.arange(r["off"].shape[1]) * C.DT
    tc = np.arange(r["risk_p"].shape[0]) * C.CTRL_PERIOD
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(t, r["per"][:, link] * 100, color="#e1812c", label="Packet error rate (%)")
    ax[0].fill_between(t, 0, 1, where=~r["up"][:, link].astype(bool), transform=ax[0].get_xaxis_transform(),
                       color="red", alpha=0.15, label="link down")
    ax[0].set_ylabel("PER (%)")
    a2 = ax[0].twinx(); a2.plot(tc, np.clip(r["risk_p"][:, link], 0, 1), color="k", lw=1, label="Predicted P(fail in 15 s)")
    a2.set_ylabel("Failure probability"); a2.set_ylim(0, 1.05)
    ax[0].set_title(f"Failed link {LINKS[link][0]}–{LINKS[link][1]}: telemetry and prediction")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="upper left")
    win = int(1.0 / C.DT)
    for m, d in D.items():
        lost = (d["off"] - d["deliv"]).sum(0); off = d["off"].sum(0)
        k = np.ones(win)
        lr = np.convolve(lost, k, "same") / np.convolve(off, k, "same") * 100
        ax[1].plot(t, lr, color=COL[m], lw=1.2, label=LABEL[m])
    ax[1].set_yscale("symlog", linthresh=0.1); ax[1].set_ylabel("Loss rate, 1 s (%)")
    ax[1].legend(fontsize=7, frameon=False, ncol=2); ax[1].set_title("Packet loss over time (all tenants)")
    # affected tenant: largest share on the failed link at onset
    Al = None
    from .topology import Network
    net = Network()
    aff = int(np.argmax(net.A_link[:, 0, link]))
    for k in range(C.K_PATHS):
        ax[2].plot(t, r["U"][:, aff, k], lw=1.4, label=f"path {k}: {'-'.join(net.paths[C.TENANTS[aff]][k])}")
    ax[2].plot(t, D["FRR"]["U"][:, aff, 0], "k--", lw=1, label="FRR: share on primary")
    ax[2].set_ylabel("Traffic share"); ax[2].legend(fontsize=7, frameon=False)
    ax[2].set_title(f"RAPP split for tenant {C.TENANTS[aff]} (SRv6 policy weights)")
    s_b = net.site_idx[aff]
    sites = sorted(set(s_b.tolist()))
    for si in sites:
        ax[3].step(t, r["rep_sh"][:, si] + r["rep_t"][:, aff, si], where="post", lw=1.4, label=f"RAPP @ {C.SITES[si]}")
        ax[3].step(t, D["FRR"]["rep_sh"][:, si] + D["FRR"]["rep_t"][:, aff, si], "--", where="post", lw=1, label=f"FRR+HPA @ {C.SITES[si]}")
    ax[3].set_ylabel("Ready replicas"); ax[3].set_xlabel("Time (s)"); ax[3].legend(fontsize=7, frameon=False, ncol=2)
    ax[3].set_title(f"Ready VNF replicas (shared FW/DPI + tenant {C.TENANTS[aff]} NAT/LB)")
    for a in ax:
        a.axvline(onset, color="grey", ls=":", lw=1); a.axvline(cut, color="red", ls=":", lw=1)
        a.set_xlim(max(0, onset - 30), min(C.T_SIM, end + 20))
    fig.suptitle(f"Representative run ({label})", y=1.0)
    fig.savefig(f"{FIG}/{out}"); plt.close(fig)


def fig_predictor():
    if not os.path.exists("results/raw/predictor_eval.npz"):
        return
    E = np.load("results/raw/predictor_eval.npz", allow_pickle=True)
    p, y = E["p"], E["y"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color="#c44e52"); ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[0].set_title(f"ROC (AUC = {float(E['auc']):.3f})")
    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, color="#c44e52"); ax[1].axhline(y.mean(), color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title(f"Precision-recall (AP = {float(E['ap']):.3f})")
    bins = np.linspace(0, 1, 11); idx = np.digitize(p, bins) - 1
    xs, ys, ns = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 50:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    ax[2].plot([0, 1], [0, 1], "k:", lw=0.8); ax[2].plot(xs, ys, "o-", color="#c44e52")
    ax[2].set_xlabel("Predicted probability"); ax[2].set_ylabel("Observed frequency")
    ax[2].set_title(f"Calibration (Brier = {float(E['brier']):.4f})")
    imp = E["feat_importance"]; o = np.argsort(imp)
    ax[3].barh(np.array(FEATURES)[o], imp[o], color="#4c72b0")
    ax[3].set_title("Permutation importance (Δ AP)"); ax[3].tick_params(axis="y", labelsize=7)
    fig.suptitle("Failure predictor on held-out telemetry (disjoint seeds)", y=1.04)
    fig.savefig(f"{FIG}/12_predictor_quality.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    types = list(E["lead_types"]); vals = list(E["lead_vals"])
    data = [np.array(v, float)[~np.isnan(np.array(v, float))] for v in vals]
    det = [np.mean(~np.isnan(np.array(v, float))) for v in vals]
    ax.boxplot([d if len(d) else [np.nan] for d in data])
    ax.set_xticks(range(1, len(types) + 1))
    ax.set_xticklabels([f"{t}\n(detected {d*100:.0f}%)" for t, d in zip(types, det)])
    ax.axhspan(*C.POD_START, color="grey", alpha=0.2, label="pod start-up time")
    ax.set_ylabel("Warning lead time before cut (s)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Lead time at p > 0.5 (false alarms: {float(E['far']):.2f} per link-hour)")
    fig.savefig(f"{FIG}/13_predictor_lead_time.png"); plt.close(fig)


def fig_noise():
    f = "results/raw/noise_sweep.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for sc, c in zip(sorted(d.scenario.unique()), ["#c44e52", "#4c72b0"]):
        ds = d[d.scenario == sc]
        base = ds[ds.pred_noise == 0].set_index("seed").loss_window
        xs, mu, lo, hi, dm, dlo, dhi = [], [], [], [], [], [], []
        for sig, g in ds.groupby("pred_noise"):
            m, l, h = boot_ci(g.loss_window * 100)
            diff = (g.set_index("seed").loss_window - base).dropna() * 100
            a, b, e = boot_ci(diff)
            xs.append(sig); mu.append(m); lo.append(m - l); hi.append(h - m)
            dm.append(a); dlo.append(a - b); dhi.append(e - a)
        axes[0].errorbar(xs, mu, yerr=[lo, hi], marker="o", color=c, capsize=3, label=SCN.get(sc, sc))
        axes[1].errorbar(xs, dm, yerr=[dlo, dhi], marker="o", color=c, capsize=3, label=SCN.get(sc, sc))
    axes[0].set_ylabel("Event-window loss (%)"); axes[0].set_title("Mean loss (95% bootstrap CI)")
    axes[1].set_ylabel("Extra loss vs. noise-free predictor (pp)"); axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_title("Paired increase over the same seeds")
    for a in axes:
        a.set_xlabel("Std of Gaussian noise added to the predictor logit"); a.legend(fontsize=8, frameon=False)
    fig.suptitle("Robustness of RAPP to prediction error (15 seeds per point)", y=1.04)
    fig.savefig(f"{FIG}/14_prediction_error_sweep.png"); plt.close(fig)


def fig_solve(df):
    r = df[df.method == "RAPP"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(r.solve_ms_mean, bins=30, color="#c44e52", alpha=0.8, label="mean per run")
    ax.hist(r.solve_ms_p95, bins=30, color="#4c72b0", alpha=0.6, label="p95 per run")
    ax.axvline(C.CTRL_PERIOD * 1000, color="k", ls="--", label="control period (500 ms)")
    ax.set_xlabel("MPC solve time (ms)"); ax.set_ylabel("Runs"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Controller computation time (single CPU core, Python)")
    fig.savefig(f"{FIG}/15_mpc_solve_time.png"); plt.close(fig)


def stats(df):
    os.makedirs(TAB, exist_ok=True)
    rows = []
    for sc in SCENARIOS:
        for m in MAIN + ABL[1:]:
            d = df[(df.scenario == sc) & (df.method == m)]
            r = dict(scenario=sc, method=m, n=len(d))
            for met in ["loss_window", "loss_window_A", "loss_window_B", "loss_window_C", "loss_total",
                        "p95_delay_A", "sla_viol_A", "churn_Gb", "offprimary_Gb", "replica_seconds",
                        "lostGb_down", "lostGb_per", "lostGb_link_overflow", "lostGb_vnf_overflow", "activations"]:
                mu, lo, hi = boot_ci(d[met])
                r[met] = mu; r[met + "_ci_lo"] = lo; r[met + "_ci_hi"] = hi
            rows.append(r)
    pd.DataFrame(rows).to_csv(f"{TAB}/summary_by_scenario_method.csv", index=False)
    tests = []
    for sc in SCENARIOS:
        a = df[(df.scenario == sc) & (df.method == "RAPP")].set_index("seed")
        for m in MAIN[:-1] + ABL[1:]:
            b = df[(df.scenario == sc) & (df.method == m)].set_index("seed")
            j = a.join(b, lsuffix="_rapp", rsuffix="_other", how="inner")
            x, yv = j["loss_window_rapp"], j["loss_window_other"]
            try:
                stat, pv = wilcoxon(x, yv) if (x != yv).any() else (np.nan, 1.0)
            except ValueError:
                stat, pv = np.nan, 1.0
            red = 1 - x.mean() / yv.mean() if yv.mean() > 0 else np.nan
            tests.append(dict(scenario=sc, baseline=m, n=len(j), mean_loss_rapp_pct=x.mean() * 100,
                              mean_loss_other_pct=yv.mean() * 100, relative_reduction_pct=red * 100,
                              rapp_better_in_seeds=int((x < yv).sum()), wilcoxon_p=pv))
    pd.DataFrame(tests).to_csv(f"{TAB}/paired_wilcoxon_rapp_vs_others.csv", index=False)


def main():
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv("results/raw/runs.csv")
    fig_loss(df); fig_tenant(df); fig_causes(df); fig_delay_sla(df); fig_cost(df)
    fig_ablation(df)
    import glob
    ex = sorted(glob.glob("results/raw/example_*_RAPP.npz"))
    if ex:
        for n, f in enumerate(ex):
            pre = f[:-len("_RAPP.npz")]
            tag = os.path.basename(pre).replace("example_", "")
            fig_timeline(pre, f"11{chr(97 + n)}_timeline_{tag}.png", tag)
    else:
        fig_timeline()
    fig_predictor(); fig_noise(); fig_solve(df); stats(df); fig_per_link(df)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()


def n1_headroom():
    """For each physical link: the best achievable max utilisation after its failure
    (LP over the tenants' candidate paths, background rerouted by IGP, mean demands).
    > 1 means no routing can avoid congestion (network not N-1 dimensioned for that link)."""
    from scipy.optimize import linprog
    from .topology import Network
    net = Network()
    T, K = len(C.TENANTS), C.K_PATHS
    lam = np.array([C.TENANT_DEMAND[t] for t in C.TENANTS])
    out = {}
    for l in range(net.n_links):
        bg = net.route_background(net.bg_demand, {l})
        ok = (net.A_link[:, :, l] == 0) & net.path_valid
        nv = T * K + 1
        c = np.zeros(nv); c[-1] = 1
        A_ub, b_ub = [], []
        for a in range(net.n_arcs):
            if net.arc_link[a] == l:
                continue
            row = np.zeros(nv)
            row[:-1] = (lam[:, None] * net.A[:, :, a]).ravel()
            row[-1] = -net.cap[a]
            A_ub.append(row); b_ub.append(-bg[a])
        A_eq, b_eq = [], []
        for i in range(T):
            row = np.zeros(nv); row[i * K:(i + 1) * K] = 1; A_eq.append(row); b_eq.append(1)
        bounds = [(0, 1 if ok.ravel()[j] else 0) for j in range(T * K)] + [(0, None)]
        if not ok.any(1).all():
            out[l] = np.inf; continue
        r = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds)
        out[l] = r.x[-1] if r.success else np.inf
    return out


def fig_per_link(df):
    h = n1_headroom()
    pd.DataFrame([dict(link=f"{LINKS[l][0]}-{LINKS[l][1]}", link_id=l, best_max_util_after_failure=v)
                  for l, v in h.items()]).to_csv(f"{TAB}/n_minus_1_headroom.csv", index=False)
    sub = df[df.scenario.isin(["S1_degrade_cut", "S3_sudden_cut"])].copy()
    sub["feasible"] = sub.ev_link.map(lambda l: h.get(int(l), np.inf) <= 0.95)
    if (~sub.feasible).sum() == 0:
        return   # every failed link was N-1 feasible: nothing to split (table still written)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, feas, ttl in zip(axes, [True, False], ["Failed link is N-1 feasible (a congestion-free reroute exists)",
                                                   "Failed link is NOT N-1 feasible (congestion unavoidable)"]):
        x = np.arange(2); w = 0.8 / len(MAIN)
        for j, m in enumerate(MAIN):
            mu = [sub[(sub.scenario == sc) & (sub.method == m) & (sub.feasible == feas)].loss_window.mean() * 100
                  for sc in ["S1_degrade_cut", "S3_sudden_cut"]]
            ax.bar(x + (j - 2) * w, mu, w, color=COL[m], label=LABEL[m])
        n = sub[(sub.feasible == feas) & (sub.method == "RAPP")].groupby("scenario").size()
        ax.set_xticks(x); ax.set_xticklabels([f"{SCN[s]}\n(n={n.get(s, 0)})" for s in ["S1_degrade_cut", "S3_sudden_cut"]])
        ax.set_title(ttl, fontsize=9); ax.set_yscale("log")
    axes[0].set_ylabel("Event-window loss (%)"); axes[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.savefig(f"{FIG}/16_loss_by_n1_feasibility.png"); plt.close(fig)
