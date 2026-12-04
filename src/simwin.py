"""Simulator loss on exactly the windows used in the emulation runs."""
import sys, json, numpy as np
from . import config as C
from .topology import Network
from .failures import generate
from .experiment import target_links, precompute_risk
from .sim import Simulation
from .predictor import Predictor


def run(jobs):
    net = Network(); pred = Predictor.load("models/predictor.pkl"); out = []
    for sc, sd, m, a, b in jobs:
        imp = generate(sc, net.n_links, int(C.T_SIM / C.DT), np.random.default_rng(sd), target_links(net))
        r = Simulation(net, imp, m, sd, risk=precompute_risk(pred, imp)).run()
        wa, wb = int(a / C.DT), int(b / C.DT)
        off, dv = r["off"][:, wa:wb], r["deliv"][:, wa:wb]
        out.append(dict(scenario=sc, seed=sd, method=m, sim_loss=float(1 - dv.sum() / off.sum()),
                        sim_loss_t=(1 - dv.sum(1) / off.sum(1)).tolist()))
    return out


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1]))
    json.dump(run(jobs), open(sys.argv[2], "w"))
