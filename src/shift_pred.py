"""Predictor detection rate and lead time on S1 events under shifted degradation profiles."""
import numpy as np, pandas as pd
from . import config as C, failures as F
from .experiment import precompute_risk, target_links, TEST_SEED0
from .predictor import Predictor
from .topology import Network

PROFILES = {"trained": {}, "fast": {"D": (5.0, 15.0)}, "faint": {"per_max": (0.005, 0.02), "cap_drop": (0.05, 0.15)}}
DEFAULT = dict(F.PROFILE)


def main(n=60):
    net, pred = Network(), Predictor.load("models/predictor.pkl")
    rows = []
    for name, prof in PROFILES.items():
        F.PROFILE.clear(); F.PROFILE.update(DEFAULT); F.PROFILE.update(prof)
        for k in range(n):
            seed = TEST_SEED0 + k
            imp = F.generate("S1_degrade_cut", net.n_links, int(C.T_SIM / C.DT), np.random.default_rng(seed), target_links(net))
            ev = imp.events[0]; l = ev["link"]
            p = precompute_risk(pred, imp)["p"][:, l]
            t = np.arange(len(p)) * C.CTRL_PERIOD
            pre = (t >= ev["onset"]) & (t < ev["cut"])
            hit = np.where(pre & (p > 0.5))[0]
            rows.append(dict(profile=name, seed=seed, ramp_s=ev["cut"] - ev["onset"], detected=len(hit) > 0,
                             lead_s=ev["cut"] - t[hit[0]] if len(hit) else 0.0))
    df = pd.DataFrame(rows)
    s = df.groupby("profile").agg(detected=("detected", "mean"), median_lead_s=("lead_s", lambda x: np.median(x[x > 0]) if (x > 0).any() else 0),
                                  median_ramp_s=("ramp_s", "median"))
    s.round(3).to_csv("results/tables/v3_shift_predictor.csv"); print(s.round(3))


if __name__ == "__main__":
    main()
