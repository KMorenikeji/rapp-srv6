import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .plots import boot_ci
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
M = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
COL = {"FRR": "#4c72b0", "FRR-PS": "#64b5cd", "L2": "#55a868", "RAPP": "#c44e52", "RAPP+": "#7a1f2b"}
F = ["S1_degrade_cut", "S2_brownout", "S3_sudden_cut", "S4_flapping"]
SL = ["S1", "S2", "S3", "S4"]


def bars(ax, groups, getter, xl):
    w = 0.8 / len(M); x = np.arange(len(groups))
    for j, m in enumerate(M):
        mu, lo, hi = [], [], []
        for g in groups:
            a, l, h = boot_ci(getter(g, m) * 100); mu.append(a); lo.append(a - l); hi.append(h - a)
        ax.bar(x + (j - 2) * w, mu, w, yerr=[lo, hi], capsize=1.5, color=COL[m], label=m, error_kw=dict(lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_yscale("log")


def main():
    n = pd.read_csv("results/raw/runs_v3_nsfnet.csv")
    s = pd.read_csv("results/raw/runs_v3_state_post.csv")
    h = pd.read_csv("results/raw/runs_v3_shift.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1, 0.8]))
    bars(ax[0], F, lambda g, m: n[(n.scenario == g) & (n.method == m)].loss_window, SL)
    ax[0].set_ylabel("Event-window loss (%)"); ax[0].set_title("(a) Second topology: NSFNET")
    Ts = [0, 0.5, 1, 2]
    for m in M:
        y = [s[(s.scenario.isin(F)) & (s.method == m)].groupby("scenario")[f"L{T}"].mean().mean() * 100 for T in Ts]
        ax[1].plot(Ts, y, marker="o", color=COL[m], label=m)
    ax[1].set_yscale("log"); ax[1].set_xticks(Ts); ax[1].set_xlabel("Session re-establishment time (s)")
    ax[1].set_ylabel("Mean event-window loss, S1 to S4 (%)"); ax[1].set_title("(b) Stateful network functions")
    bars(ax[2], ["fast", "faint"], lambda g, m: h[(h["shift"] == g) & (h.method == m)].loss_window,
         ["fast\n(5 to 15 s ramp)", "faint\n(PER at most 2%)"])
    ax[2].set_title("(c) Unseen S1 failure profiles")
    h0, l0 = ax[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.15))
    from matplotlib.ticker import FuncFormatter
    for a in ax: a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
    fig.savefig("results/figures/25_v3_robustness.png", dpi=300); fig.savefig("results/figures/25_v3_robustness.pdf")


if __name__ == "__main__":
    main()
