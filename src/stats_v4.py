import numpy as np, pandas as pd
from scipy.stats import wilcoxon
FAIL = ["S1_degrade_cut", "S2_brownout", "S3_sudden_cut", "S4_flapping"]


def pooled(f, m, ref, n=30, B=2000):
    pb = {s: f[(f.method == m) & (f.scenario == s)].sort_values("seed").loss_window.values for s in FAIL}
    pr = {s: f[(f.method == ref) & (f.scenario == s)].sort_values("seed").loss_window.values for s in FAIL}
    mb = np.mean([pb[s].mean() for s in FAIL]); mr = np.mean([pr[s].mean() for s in FAIL])
    rng = np.random.default_rng(0); reds = []
    for _ in range(B):
        idx = {s: rng.integers(0, n, n) for s in FAIL}
        bb = np.mean([pb[s][idx[s]].mean() for s in FAIL]); rr = np.mean([pr[s][idx[s]].mean() for s in FAIL])
        reds.append(1 - rr / bb)
    x = np.concatenate([pr[s] for s in FAIL]); y = np.concatenate([pb[s] for s in FAIL])
    return dict(ref=ref, base=m, base_pct=100 * mb, ref_pct=100 * mr, red=100 * (1 - mr / mb),
                lo=100 * np.percentile(reds, 2.5), hi=100 * np.percentile(reds, 97.5),
                p=wilcoxon(x, y).pvalue, better=int((x < y).sum()), n=len(x))


if __name__ == "__main__":
    v = pd.read_csv("results/raw/runs_v2.csv"); m = pd.read_csv("results/raw/runs_mig.csv")
    d = pd.concat([v, m]); f = d[d.scenario.isin(FAIL)]
    print("== MIG (synthetic traffic)")
    print(d[d.method == "MIG"].groupby("scenario").loss_window.mean().mul(100).round(3).to_dict())
    print(d[(d.method == "MIG") & (d.scenario == "S5_failure_free")][["replica_seconds"]].mean().to_dict() if "replica_seconds" in d else "")
    for ref in ["RAPP", "RAPP+"]:
        print(pooled(f, "MIG", ref))
    for sc in FAIL:
        a = d[(d.method == "RAPP+") & (d.scenario == sc)].sort_values("seed").loss_window.values
        b = d[(d.method == "MIG") & (d.scenario == sc)].sort_values("seed").loss_window.values
        print(sc, "RAPP+ vs MIG red %.1f%%" % (100 * (1 - a.mean() / b.mean())), "p=%.2g" % wilcoxon(a, b).pvalue)
