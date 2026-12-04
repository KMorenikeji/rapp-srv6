"""Data figures redrawn in the house style of Computer Networks articles."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from .cn_figs import STYLE, save, OUT
from .plots import boot_ci
from . import config as C

plt.rcParams.update(STYLE)
COL = {"OSPF": "#8c8c8c", "FRR": "#1f4e8c", "THR": "#e08a2b", "FRR-PS": "#4fa3c7", "L2": "#3a8a3a",
       "RAPP": "#c0392b", "RAPP+": "#6b1d2a", "RAPP+WS": "#e67e22", "RAPP-noTight": "#9b7a5a"}
MK = {"OSPF": "v", "FRR": "o", "THR": "D", "FRR-PS": "s", "L2": "^", "RAPP": "P", "RAPP+": "*", "RAPP+WS": "X",
      "RAPP-noTight": "h"}
HT = {"FRR": "", "FRR-PS": "///", "L2": "\\\\\\", "RAPP": "xx", "RAPP+": "", "THR": "..", "OSPF": "--"}
LAB = {"OSPF": "OSPF", "FRR": "FRR", "THR": "THR", "FRR-PS": "FRR-PS", "L2": "L2", "RAPP": "RAPP",
       "RAPP+": "RAPP+", "RAPP+WS": "RAPP with warm standby", "RAPP-noTight": "RAPP w/o chance tightening"}
SC = {"S1_degrade_cut": "S1 degradation then cut", "S2_brownout": "S2 brownout", "S3_sudden_cut": "S3 sudden cut",
      "S4_flapping": "S4 flapping"}
F4 = list(SC)
plain = FuncFormatter(lambda v, _: f"{v:g}")


def logfmt(ax):
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))


def top_legend(fig, ax, ncol, y=1.02, handles=None):
    h, l = ax.get_legend_handles_labels() if handles is None else handles
    fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y))


def panel(ax, k, text):
    ax.set_xlabel((ax.get_xlabel() + "\n" if ax.get_xlabel() else "") + f"({'abcdefgh'[k]}) {text}", linespacing=1.7)


# ------------------------------------------------------------------ timeline of one S1 run
def fig_timeline():
    from .topology import Network, LINKS
    pre = "results/raw/example_S1_degrade_cut_seed50003"
    ms = ["OSPF", "FRR", "THR", "L2", "RAPP"]
    D = {m: np.load(f"{pre}_{m}.npz", allow_pickle=True) for m in ms}
    r = D["RAPP"]; onset, cut, end, link = r["events"]; link = int(link)
    t = np.arange(r["off"].shape[1]) * C.DT; tc = np.arange(r["risk_p"].shape[0]) * C.CTRL_PERIOD
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw=dict(hspace=0.32))
    a = ax[0]
    a.plot(t, r["per"][:, link] * 100, color="#e08a2b", lw=1.0, label="Packet error rate")
    a.fill_between(t, 0, 1, where=~r["up"][:, link].astype(bool), transform=a.get_xaxis_transform(),
                   color="#c0392b", alpha=0.13, lw=0, label="Link down")
    a.set_ylabel("PER (%)")
    a2 = a.twinx(); a2.plot(tc, np.clip(r["risk_p"][:, link], 0, 1), color="k", lw=1.2, label="Predicted $p_l$")
    a2.set_ylabel("Failure probability"); a2.set_ylim(0, 1.05); a2.tick_params(direction="in"); a2.grid(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3)
    a.set_title(f"(a) Telemetry and predicted risk on the failed link {LINKS[link][0]}–{LINKS[link][1]}", loc="left")
    win = int(1.0 / C.DT); k1 = np.ones(win)
    for m in ms:
        d = D[m]; lost = (d["off"] - d["deliv"]).sum(0); off = d["off"].sum(0)
        lr = np.convolve(lost, k1, "same") / np.convolve(off, k1, "same") * 100
        ax[1].plot(t, lr, color=COL[m], lw=1.6 if m == "RAPP" else 1.0, label=LAB[m], zorder=5 if m == "RAPP" else 2)
    ax[1].set_yscale("symlog", linthresh=0.1); ax[1].set_ylabel("Loss rate, 1 s (%)")
    ax[1].yaxis.set_major_formatter(plain)
    ax[1].legend(loc="upper left", ncol=5)
    ax[1].set_ylim(0, 300)
    ax[1].set_title("(b) Packet loss over time, all tenants", loc="left")
    net = Network(); aff = int(np.argmax(net.A_link[:, 0, link]))
    pcol = ["#1f4e8c", "#3a8a3a", "#e08a2b", "#6e4a9e"]
    for k in range(C.K_PATHS):
        ax[2].plot(t, r["U"][:, aff, k], lw=1.4, color=pcol[k],
                   label=f"List {k + 1}, site {C.SITES[int(net.site_idx[aff][k])]}")
    ax[2].plot(t, D["FRR"]["U"][:, aff, 0], "k--", lw=1.0, label="FRR: share on list 1")
    ax[2].set_ylabel("Traffic share"); ax[2].set_ylim(-0.05, 1.1); ax[2].legend(loc="center right", ncol=1)
    ax[2].set_title(f"(c) RAPP split of tenant {C.TENANTS[aff]} over its segment lists", loc="left")
    sites = sorted(set(net.site_idx[aff].tolist()))
    sc = ["#1f4e8c", "#c0392b", "#3a8a3a", "#6e4a9e"]
    for j, si in enumerate(sites):
        ax[3].step(t, r["rep_sh"][:, si] + r["rep_t"][:, aff, si], where="post", lw=1.5, color=sc[j],
                   label=f"RAPP, {C.SITES[si]}")
        ax[3].step(t, D["FRR"]["rep_sh"][:, si] + D["FRR"]["rep_t"][:, aff, si], "--", where="post", lw=1.0,
                   color=sc[j], label=f"FRR, {C.SITES[si]}")
    ax[3].set_ylabel("Ready replicas"); ax[3].set_xlabel("Time (s)"); ax[3].legend(loc="upper left", ncol=4)
    ax[3].set_title(f"(d) Ready replicas (shared FW+DPI and tenant {C.TENANTS[aff]} NAT+LB)", loc="left")
    ax[3].set_ylim(top=ax[3].get_ylim()[1] + 2)
    for x in ax:
        x.axvline(onset, color="#555555", ls=":", lw=0.9); x.axvline(cut, color="#c0392b", ls=":", lw=0.9)
        x.set_xlim(max(0, onset - 30), min(C.T_SIM, end + 20))
    save(fig, "fig_timeline", convert=False)


def net_site(path):
    for n in path:
        if n in C.SITES: return n
    return path[1]


# ------------------------------------------------------------------ loss by cause
def fig_causes():
    d = pd.read_csv("results/raw/runs_v2.csv")
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
    causes = [("lostGb_down", "Dead link", "#4d4d4d", ""), ("lostGb_per", "Packet errors", "#e08a2b", "..."),
              ("lostGb_link_overflow", "Link overflow", "#1f4e8c", "///"),
              ("lostGb_vnf_overflow", "Pool overflow (pods not ready)", "#c0392b", "xx")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), gridspec_kw=dict(wspace=0.38))
    for k, (ax, sc) in enumerate(zip(axes, F4)):
        bottom = np.zeros(len(ms))
        for col, lab, c, h in causes:
            v = np.array([d[(d.scenario == sc) & (d.method == m)][col].mean() for m in ms])
            ax.bar(range(len(ms)), v, bottom=bottom, color=c, hatch=h, edgecolor="white", lw=0.3, label=lab, width=0.7)
            bottom += v
        ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=55, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", which="both", top=False, length=0); ax.grid(axis="x", visible=False)
        panel(ax, k, SC[sc].split(" ", 1)[0])
    axes[0].set_ylabel("Lost traffic per run (Gb)")
    top_legend(fig, axes[0], 4)
    save(fig, "fig_causes", convert=False)


# ------------------------------------------------------------------ congestion loss vs LP estimate
def fig_bound():
    from .plots_v2 import load
    d = load()
    ms = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
    scs = ["S1_degrade_cut", "S3_sudden_cut", "S4_flapping"]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    x = np.arange(len(scs)); w = 0.8 / (len(ms) + 1)
    for j, m in enumerate(ms + ["bound"]):
        mu, lo, hi = [], [], []
        for sc in scs:
            sub = d[(d.scenario == sc) & (d.method == ("RAPP" if m == "bound" else m)) & (~d.feasible)]
            v = sub.bound_overflowGb if m == "bound" else sub.cong_incl_bg
            a, l, h = boot_ci(v); mu.append(a); lo.append(a - l); hi.append(h - a)
        ax.bar(x + (j - len(ms) / 2) * w, mu, w * 0.92, yerr=[lo, hi],
               color="white" if m == "bound" else COL[m], edgecolor="black" if m == "bound" else "white",
               hatch="////" if m == "bound" else HT.get(m, ""), lw=0.6,
               label="LP estimate of unavoidable loss" if m == "bound" else LAB[m], error_kw=dict(lw=0.7, capsize=2))
    ax.set_xticks(x); ax.set_xticklabels([SC[s] for s in scs]); ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", which="both", top=False, length=0)
    ax.set_ylabel("Congestion loss incl.\nbackground traffic (Gb)")
    top_legend(fig, ax, 6, y=0.98)
    save(fig, "fig_bound", convert=False)


def _sweep(df, xs, xcol, ms, scs, xticks, xlabel, name, ylab="Event-window loss (%)"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.25))
    for k, (ax, sc) in enumerate(zip(axes, scs)):
        for m in ms:
            mu, lo, hi = [], [], []
            for v in xs:
                a, l, h = boot_ci(df[(df.scenario == sc) & (df.method == m) & (df[xcol] == v)].loss_window * 100)
                mu.append(a); lo.append(a - l); hi.append(h - a)
            ax.errorbar(range(len(xs)), mu, yerr=[lo, hi], marker=MK[m], color=COL[m], label=LAB[m],
                        ms=6 if m in ("RAPP+", "RAPP+WS") else 4.5, lw=1.2, elinewidth=0.7)
        ax.set_yscale("log"); logfmt(ax)
        ax.set_xticks(range(len(xs))); ax.set_xticklabels(xticks)
        ax.set_xlabel(xlabel); panel(ax, k, SC[sc])
    axes[0].set_ylabel(ylab)
    top_legend(fig, axes[0], len(ms))
    save(fig, name, convert=False)


def fig_podstart():
    ps = pd.read_csv("results/raw/pod_start_sweep.csv")
    order = ["(3.0, 8.0)", "(1.0, 2.0)", "(0.2, 0.5)", "(0.05, 0.1)"]
    _sweep(ps, order, "pod_start", ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+WS"], ["S1_degrade_cut", "S3_sudden_cut"],
           ["3–8 s", "1–2 s", "0.2–0.5 s", "0.05–0.1 s"], "Pod start-up time", "fig_podstart")


def fig_load():
    ls = pd.read_csv("results/raw/load_sweep.csv")
    _sweep(ls, [1.0, 1.15, 1.3], "load", ["FRR", "L2", "RAPP", "RAPP-noTight", "RAPP+"],
           ["S1_degrade_cut", "S3_sudden_cut"], ["100%", "115%", "130%"], "Tenant demand (% of nominal)", "fig_load")


# ------------------------------------------------------------------ robustness
def fig_robustness():
    n = pd.read_csv("results/raw/runs_v3_nsfnet.csv")
    s = pd.read_csv("results/raw/runs_v3_state_post.csv")
    h = pd.read_csv("results/raw/runs_v3_shift.csv")
    M = ["FRR", "FRR-PS", "L2", "RAPP", "RAPP+"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1, 0.85], wspace=0.32))

    def bars(a, groups, get, xl):
        w = 0.8 / len(M); x = np.arange(len(groups))
        for j, m in enumerate(M):
            mu, lo, hi = [], [], []
            for g in groups:
                q, l, hh = boot_ci(get(g, m) * 100); mu.append(q); lo.append(q - l); hi.append(hh - q)
            a.bar(x + (j - 2) * w, mu, w * 0.92, yerr=[lo, hi], color=COL[m], hatch=HT[m], edgecolor="white", lw=0.3,
                  label=LAB[m], error_kw=dict(lw=0.6, capsize=1.5))
        a.set_xticks(x); a.set_xticklabels(xl); a.set_yscale("log"); logfmt(a)
        a.grid(axis="x", visible=False); a.tick_params(axis="x", which="both", top=False, length=0)
    F = list(SC)
    bars(ax[0], F, lambda g, m: n[(n.scenario == g) & (n.method == m)].loss_window, ["S1", "S2", "S3", "S4"])
    ax[0].set_ylabel("Event-window loss (%)"); panel(ax[0], 0, "NSFNET")
    Ts = [0, 0.5, 1, 2]
    for m in M:
        y = [s[(s.scenario.isin(F)) & (s.method == m)].groupby("scenario")[f"L{T}"].mean().mean() * 100 for T in Ts]
        ax[1].plot(Ts, y, marker=MK[m], color=COL[m], label=LAB[m], ms=6 if m == "RAPP+" else 4.5)
    ax[1].set_yscale("log"); logfmt(ax[1]); ax[1].set_xticks(Ts)
    ax[1].set_xlabel("Re-establishment time $T_s$ (s)"); ax[1].set_ylabel("Mean loss, S1 to S4 (%)")
    panel(ax[1], 1, "Stateful functions")
    bars(ax[2], ["fast", "faint"], lambda g, m: h[(h["shift"] == g) & (h.method == m)].loss_window, ["Fast", "Faint"])
    ax[2].set_ylabel("S1 loss (%)"); panel(ax[2], 2, "Unseen profiles")
    top_legend(fig, ax[0], 5)
    save(fig, "fig_robustness", convert=False)


if __name__ == "__main__":
    for f in (fig_timeline, fig_causes, fig_bound, fig_podstart, fig_load, fig_robustness):
        f(); print(f.__name__)
