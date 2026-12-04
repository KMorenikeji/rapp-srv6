"""Figures restyled to the conventions of Computer Networks articles:
full axis frames, light dashed grid, inward ticks, framed legends, sans-serif
type, no titles printed on the figure, and panel labels (a), (b), ... placed
under each panel (or at the top left of stacked panels)."""
import os, string
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure as mf
import matplotlib.axes as ma
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.environ.get("CN_OUT", "/home/claude/paper/cn/figs")
os.makedirs(OUT, exist_ok=True)

STYLE = {
    "font.family": "Liberation Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": 0.5, "grid.color": "#c8c8c8",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.frameon": True, "legend.edgecolor": "#4d4d4d", "legend.fancybox": False, "legend.framealpha": 1.0,
    "lines.linewidth": 1.3, "lines.markersize": 4.5, "errorbar.capsize": 2.5,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}
plt.rcParams.update(STYLE)
MARK = {"OSPF": "v", "FRR": "o", "THR": "D", "FRR-PS": "s", "L2": "^", "RAPP": "P", "RAPP+": "*", "RAPP+WS": "X",
        "RAPP-noTight": "h"}


def cnify(fig, stacked=False):
    """Move axis titles to panel labels and enforce the frame/legend style."""
    axes = [a for a in fig.axes if a.get_visible() and a.get_label() != "<colorbar>" and not getattr(a, "_twin", False)]
    titled = [a for a in axes if a.get_title()]
    if len(titled) == 1 and len(axes) == 1:
        titled[0].set_title("")
    else:
        pos = sorted(titled, key=lambda a: (-round(a.get_position().y1, 2), a.get_position().x0))
        for k, a in enumerate(pos):
            t = a.get_title(); a.set_title("")
            lab = f"({string.ascii_lowercase[k]}) {t}"
            if stacked:
                a.set_title(lab, loc="left", fontsize=8.5)
            else:
                a.set_xlabel((a.get_xlabel() + "\n" if a.get_xlabel() else "") + lab, linespacing=1.6)
    for a in fig.axes:
        for s in a.spines.values():
            s.set_visible(True); s.set_linewidth(0.8); s.set_color("#333333")
        a.tick_params(direction="in", top=True, right=True, which="both")
        a.set_axisbelow(True)
        lg = a.get_legend()
        if lg is not None:
            lg.set_frame_on(True); lg.get_frame().set_edgecolor("#4d4d4d"); lg.get_frame().set_linewidth(0.6)
            lg.get_frame().set_boxstyle("square,pad=0.2")


def save(fig, name, stacked=False, convert=True):
    if convert: cnify(fig, stacked)
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- new: motivation schematic
def fig_motivation():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    t = np.linspace(0, 80, 1601)
    tc = 30.0
    # (a) reactive: traffic arrives at the backup site at the cut, replicas follow the HPA
    a = axs[0]
    traffic = np.where(t >= tc, 1.0, 0.0)
    cap = np.where(t < tc + 22, 0.45, np.where(t < tc + 38, 0.75, 1.15))
    a.fill_between(t, np.minimum(traffic, cap), traffic, where=traffic > cap, color="#d9534f", alpha=0.35, lw=0,
                   label="Pool overflow (lost)")
    a.step(t, traffic, color="#1f4e8c", where="post", label="Traffic sent to backup site")
    a.step(t, cap, color="#6e4a9e", where="post", ls="--", label="Ready function capacity")
    a.axvline(tc, color="#333333", lw=0.8, ls=":")
    a.annotate("Link cut, BFD\n+ TI-LFA reroute", xy=(tc, 1.05), xytext=(3, 1.22), fontsize=7,
               arrowprops=dict(arrowstyle="->", lw=0.7))
    a.annotate("HPA reacts\n(15 s sync + 3-8 s\npod start)", xy=(tc + 22, 0.62), xytext=(54, 0.22), fontsize=7,
               arrowprops=dict(arrowstyle="->", lw=0.7))
    a.set_title("Reactive fast reroute")
    # (b) RAPP: pods ordered on predicted risk, traffic follows ready pods, link cut finds no traffic
    b = axs[1]
    tp, tau = 8.0, 6.0
    cap2 = np.where(t < tp + tau, 0.45, 1.15)
    shift = np.clip((t - (tp + tau)) / 7.0, 0, 1)
    b.plot(t, shift, color="#1f4e8c", label="Traffic sent to backup site")
    b.step(t, cap2, color="#6e4a9e", where="post", ls="--", label="Ready function capacity")
    b.axvline(tc, color="#333333", lw=0.8, ls=":")
    b.axvline(tp, color="#c44e52", lw=0.8, ls=":")
    b.annotate("Predicted risk rises:\npods ordered", xy=(tp, 0.95), xytext=(12, 1.22), fontsize=7,
               arrowprops=dict(arrowstyle="->", lw=0.7))
    b.annotate("Link cut: no traffic\nleft on the link", xy=(tc, 0.6), xytext=(40, 0.35), fontsize=7,
               arrowprops=dict(arrowstyle="->", lw=0.7))
    b.set_title("RAPP")
    for x in axs:
        x.set_xlim(0, 80); x.set_ylim(0, 1.45); x.set_xlabel("Time (s)")
        x.set_yticks([0, 0.5, 1.0])
    axs[0].set_ylabel("Load at backup site (normalised)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
    save(fig, "fig_motivation")


# ---------------------------------------------------------------- new: evaluation topologies
ABIL = {"STTL": (47.6, -122.3), "SNVA": (37.4, -122.0), "LOSA": (34.05, -118.25), "DNVR": (39.74, -104.99),
        "KSCY": (39.1, -94.58), "HSTN": (29.76, -95.37), "IPLS": (39.77, -86.16), "ATLA": (33.75, -84.39),
        "CHIN": (41.88, -87.63), "NYCM": (40.71, -74.0), "WASH": (38.9, -77.04)}
ABIL_L = [("STTL", "SNVA"), ("STTL", "DNVR"), ("SNVA", "LOSA"), ("SNVA", "DNVR"), ("LOSA", "HSTN"), ("DNVR", "KSCY"),
          ("KSCY", "HSTN"), ("KSCY", "IPLS"), ("HSTN", "ATLA"), ("IPLS", "ATLA"), ("IPLS", "CHIN"), ("CHIN", "NYCM"),
          ("NYCM", "WASH"), ("ATLA", "WASH")]
ABIL_INF = [7, 8, 10, 13]
NSF = {"SEA": (47.6, -122.3), "PAL": (37.4, -122.1), "SDG": (32.7, -117.2), "SLC": (40.8, -111.9),
       "BOU": (40.0, -105.3), "HOU": (29.8, -95.4), "LIN": (40.8, -96.7), "CHA": (40.1, -88.2),
       "PIT": (40.4, -80.0), "ATL": (33.7, -84.4), "ANN": (42.3, -83.7), "ITH": (42.4, -76.5),
       "PRI": (40.3, -74.7), "CPK": (39.0, -76.9)}
_N = list(NSF)
NSF_L = [(_N[a - 1], _N[b - 1]) for a, b in [(1, 2), (1, 3), (1, 8), (2, 3), (2, 4), (3, 6), (4, 5), (4, 11), (5, 6),
                                             (5, 7), (6, 10), (6, 14), (7, 8), (8, 9), (9, 10), (9, 12), (9, 13), (11, 12),
                                             (11, 13), (12, 14), (13, 14)]]


OFFS = {"NYCM": (6, 4), "WASH": (-7, -11), "CHIN": (-5, 5), "IPLS": (4, 5), "ATLA": (5, -8), "KSCY": (-5, 6),
        "SNVA": (5, -2), "LOSA": (5, -8), "HSTN": (5, -9), "DNVR": (-5, 6), "STTL": (5, 3),
        "ANN": (-5, 6), "ITH": (2, 6), "PRI": (5, 1), "CPK": (5, -9), "PIT": (-6, -9), "CHA": (-5, 6),
        "LIN": (-5, 6), "BOU": (-5, -10), "SLC": (-5, 6), "ATL": (5, -8), "HOU": (5, -9), "SDG": (5, -6),
        "PAL": (-6, -3), "SEA": (5, 3)}


def _draw_topo(ax, coord, links, sites, ingress, egress, infeas=()):
    xy = {k: (v[1], v[0]) for k, v in coord.items()}
    for i, (u, v) in enumerate(links):
        bad = i in infeas
        ax.plot([xy[u][0], xy[v][0]], [xy[u][1], xy[v][1]], color="#c0392b" if bad else "#7f8c8d",
                lw=2.0 if bad else 1.4, ls="--" if bad else "-", zorder=1)
    for n, (x, y) in xy.items():
        site = n in sites
        ax.scatter(x, y, s=95 if site else 55, marker="s" if site else "o",
                   c="#e8ddf3" if site else "white", edgecolors="#6e4a9e" if site else "#2c3e50", lw=1.2, zorder=3)
        tag = ""
        for t, s in ingress.items():
            if s == n: tag += f" {t}→"
        for t, s in egress.items():
            if s == n: tag += f" →{t}"
        off = OFFS.get(n, (4, 5))
        ax.annotate(n + tag, (x, y), xytext=off, textcoords="offset points", fontsize=6.6,
                    ha="right" if off[0] < 0 else "left",
                    fontweight="bold" if tag else "normal", zorder=4)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    xs = [p[0] for p in xy.values()]; ys = [p[1] for p in xy.values()]
    ax.set_xlim(min(xs) - 3, max(xs) + 6); ax.set_ylim(min(ys) - 2.5, max(ys) + 2.5)


def fig_topologies():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(wspace=0.05))
    _draw_topo(axs[0], ABIL, ABIL_L, ["DNVR", "KSCY", "HSTN", "IPLS", "ATLA", "WASH"],
               {"A": "STTL", "B": "LOSA", "C": "HSTN"}, {"A": "NYCM", "B": "WASH", "C": "CHIN"}, ABIL_INF)
    axs[0].set_title("Abilene (11 routers, 14 links)")
    _draw_topo(axs[1], NSF, NSF_L, ["SLC", "BOU", "LIN", "CHA", "PIT", "ATL"],
               {"A": "SEA", "B": "PAL", "C": "HOU"}, {"A": "PRI", "B": "CPK", "C": "ANN"})
    axs[1].set_title("NSFNET (14 routers, 21 links)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="#2c3e50", label="SRv6 router"),
         Line2D([], [], marker="s", ls="", mfc="#e8ddf3", mec="#6e4a9e", ms=6, label="Edge site (Kubernetes)"),
         Line2D([], [], color="#7f8c8d", lw=1.4, label="10 Gbps link"),
         Line2D([], [], color="#c0392b", lw=2.0, ls="--", label="No spare capacity after a cut")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=7.5)
    for a in axs:
        a.set_xlabel(" ")
    save(fig, "fig_topologies")


# ---------------------------------------------------------------- new: predictor quality (2 x 2)
def fig_predictor():
    from sklearn.metrics import roc_curve, precision_recall_curve
    E = np.load("results/raw/predictor_eval.npz", allow_pickle=True)
    p, y = E["p"], E["y"]
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.25))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color="#c44e52", label=f"AUC = {float(E['auc']):.3f}")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8, label="Random")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend(loc="lower right")
    ax[0].set_title("ROC")
    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, color="#c44e52", label=f"AP = {float(E['ap']):.3f}")
    ax[1].axhline(y.mean(), color="k", ls=":", lw=0.8, label="Base rate")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(loc="upper right")
    ax[1].set_title("Precision-recall")
    bins = np.linspace(0, 1, 11); idx = np.digitize(p, bins) - 1
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 50: xs.append(p[m].mean()); ys.append(y[m].mean())
    ax[2].plot([0, 1], [0, 1], "k:", lw=0.8, label="Ideal")
    ax[2].plot(xs, ys, "o-", color="#c44e52", label=f"Brier = {float(E['brier']):.3f}")
    ax[2].set_xlabel("Predicted probability"); ax[2].set_ylabel("Observed frequency"); ax[2].legend(loc="upper left")
    ax[2].set_title("Calibration")
    keep = [i for i, t in enumerate(E["lead_types"]) if str(t) != "sudden"]
    types = [str(E["lead_types"][i]) for i in keep]; vals = [E["lead_vals"][i] for i in keep]
    data = [np.array(v, float)[~np.isnan(np.array(v, float))] for v in vals]
    det = [np.mean(~np.isnan(np.array(v, float))) for v in vals]
    ax[3].axhspan(3, 8, color="#bdbdbd", alpha=0.45, label="Pod start-up", lw=0)
    ax[3].boxplot([d if len(d) else [np.nan] for d in data], widths=0.5,
                  medianprops=dict(color="#c44e52"), flierprops=dict(markersize=2))
    short = {"degrade_cut": "S1", "flap": "S4", "sudden": "S3", "brownout": "S2"}
    ax[3].set_xticks(range(1, len(types) + 1))
    ax[3].set_xticklabels([f"{short.get(t, t)}\n{d * 100:.0f}%" for t, d in zip(types, det)])
    ax[3].set_ylabel("Warning before cut (s)"); ax[3].legend(loc="upper right")
    ax[3].set_title("Lead time")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_predictor")


def run_existing():
    """Re-run the existing plotting functions with the journal style and capture their figures."""
    import importlib
    from . import plots, plots_v2, plots_v3
    NAME = {"11b": ("fig_timeline", True), "24_v2": ("fig_causes", False), "19_v2": ("fig_bound", False),
            "23_v2": ("fig_podstart", False), "25_v3": ("fig_robustness", False), "22_v2": ("fig_load", False)}
    _orig = mf.Figure.savefig
    _sup = mf.Figure.suptitle
    mf.Figure.suptitle = lambda self, *a, **k: None

    def hook(self, fname, *a, **k):
        b = os.path.basename(str(fname))
        for key, (n, st) in NAME.items():
            if b.startswith(key):
                plt.rcParams.update(STYLE)
                w, h = self.get_size_inches()
                W = 7.2 if w > 6 else w
                self.set_size_inches(W, h * W / w * (1.15 if st else 1.25))
                for ax in self.axes:
                    for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_fontsize(7.5)
                    ax.xaxis.label.set_fontsize(8.5); ax.yaxis.label.set_fontsize(8.5)
                    ax.title.set_fontsize(8.5)
                    lg = ax.get_legend()
                    if lg:
                        for t in lg.get_texts(): t.set_fontsize(7)
                cnify(self, st)
                for ax in self.axes:
                    for ln in ax.get_lines():
                        lab = ln.get_label()
                        for m, mk in MARK.items():
                            if lab.startswith(m) or plots.LABEL.get(m) == lab:
                                ln.set_marker(mk)
                    if n == "fig_bound":
                        ax.set_title("")
                for ext, dpi in (("pdf", None), ("tif", 600), ("png", 300)):
                    kw = dict(bbox_inches="tight", pad_inches=0.04)
                    if dpi: kw["dpi"] = dpi
                    if ext == "tif": kw["pil_kwargs"] = {"compression": "tiff_lzw"}
                    _orig(self, f"{OUT}/{n}.{ext}", **kw)
                return
    mf.Figure.savefig = hook
    plots.FIG = OUT; plots_v2.FIG = OUT; plots_v2.TAB = "/tmp/claude-0/tab"; os.makedirs(plots_v2.TAB, exist_ok=True)
    plt.rcParams.update(STYLE)
    plots.fig_timeline("results/raw/example_S1_degrade_cut_seed50003", "11b.png", "S1")
    d = plots_v2.load()
    plots_v2.fig24_causes_v2()
    plots_v2.fig19_bound(d)
    plots_v2.fig23_pod_start()
    import pandas as pd
    plots_v2.fig22_load(pd.read_csv("results/raw/load_sweep.csv"))
    plots_v3.main()
    mf.Figure.savefig = _orig; mf.Figure.suptitle = _sup


if __name__ == "__main__":
    fig_motivation(); fig_topologies(); fig_predictor(); run_existing()
    print(sorted(os.listdir(OUT)))
