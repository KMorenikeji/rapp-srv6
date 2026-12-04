"""Record full time series for a few representative runs (used for the timeline figures)."""
import numpy as np
from . import config as C
from .experiment import _init, target_links, precompute_risk
from . import experiment as E
from .failures import generate
from .sim import Simulation, METHODS

CASES = [("S1_degrade_cut", 50003), ("S4_flapping", 53002), ("S1_degrade_cut", 50001)]


def main(cases=CASES):
    _init("models/predictor.pkl")
    net = E._NET
    for sc, seed in cases:
        imp = generate(sc, net.n_links, int(C.T_SIM / C.DT), np.random.default_rng(seed), target_links(net))
        risk = precompute_risk(E._PRED, imp)
        ev = imp.events[0]
        for m in METHODS:
            res = Simulation(net, imp, m, seed, risk=risk).run(record_ts=True)
            np.savez_compressed(f"results/raw/example_{sc}_seed{seed}_{m}.npz", **res["ts"],
                                off=res["off"], deliv=res["deliv"], delay=res["delay"], risk_p=risk["p"],
                                up=imp.up, per=imp.per, capf=imp.capf,
                                events=np.array([ev["onset"], ev["cut"] or -1, ev["end"], ev["link"]]))
        print("example", sc, seed, "link", ev["link"])


if __name__ == "__main__":
    main()
