"""
Capacity lower bound on congestion loss (v2 analysis).

For each test run and each 1 s of its event window, solve
    min  sum_a o_a
    s.t. bg_a + sum_{i,k} lam_i U_ik A_ika - o_a <= cap_a * capf_a * up_a,   o >= 0
         sum_k U_ik = 1, U >= 0 on candidate lists that avoid down links
with the run's actual demand, background (IGP-rerouted, scaled) and impaired capacity.
sum_a o_a * 1 s is the least overflow volume (tenant + background, Gb) that ANY head-end
split over the candidate segment lists could achieve, i.e. an oracle that knows the
future demand and failure perfectly and reacts instantly. Compared with a method's
link-overflow loss + background overflow in the same window.
"""
import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.optimize import linprog
from . import config as C
from .failures import SCENARIOS, generate
from .sim import Simulation
from .topology import Network
from .experiment import TEST_SEED0, target_links, event_window

_NET = None


def _init():
    global _NET
    _NET = Network()


def lp_overflow(net, lam, bg, cap, ok_paths):
    T, K, nA = net.A.shape
    idx = [(i, k) for i in range(T) for k in range(K) if ok_paths[i, k]]
    n = len(idx)
    if n == 0:
        return np.nan
    c = np.r_[np.zeros(n), np.ones(nA)]
    Aub = np.zeros((nA, n + nA)); bub = cap - bg
    for j, (i, k) in enumerate(idx):
        Aub[:, j] = lam[i] * net.A[i, k]
    Aub[:, n:] = -np.eye(nA)
    Aeq = np.zeros((T, n + nA)); beq = np.ones(T)
    for j, (i, k) in enumerate(idx):
        Aeq[i, j] = 1
    keep = [i for i in range(T) if ok_paths[i].any()]
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq[keep], b_eq=beq[keep], bounds=[(0, None)] * (n + nA),
                  method="highs")
    return res.fun if res.success else np.nan


def bound_case(args):
    scenario, seed = args
    net = _NET
    n_steps = int(C.T_SIM / C.DT)
    rng = np.random.default_rng(seed)
    imp = generate(scenario, net.n_links, n_steps, rng, target_links(net))
    sim = Simulation(net, imp, "FRR", seed)                 # only for the paired demand / background draw
    a, b = event_window(imp, scenario)
    tot = 0.0
    cache = {}
    step = int(1.0 / C.DT)
    for s0 in range(int(a / C.DT), int(b / C.DT), step):
        sl = slice(s0, min(s0 + step, int(b / C.DT)))
        dur = (sl.stop - sl.start) * C.DT
        up = imp.up[sl].all(0)
        capf = imp.capf[sl].mean(0)
        failed = frozenset(np.where(~up)[0].tolist())
        if failed not in cache:
            cache[failed] = net.route_background(net.bg_demand, set(failed))
        bg = cache[failed] * sim.bg_mult[sl].mean()
        cap = net.cap * capf[net.arc_link] * up[net.arc_link]
        bad = (~up).astype(float)
        okp = ((net.A_link * bad[None, None, :]).sum(2) == 0) & net.path_valid
        lam = sim.lam[:, sl].mean(1)
        o = lp_overflow(net, lam, bg, cap, okp)
        tot += (0 if np.isnan(o) else o) * dur
    return dict(scenario=scenario, seed=seed, bound_overflowGb=tot)


def main(n_seeds=30, workers=2, out="results/raw/capacity_bound.csv"):
    jobs = [(sc, TEST_SEED0 + 1000 * SCENARIOS.index(sc) + k)
            for sc in SCENARIOS if sc != "S5_failure_free" for k in range(n_seeds)]
    with Pool(workers, initializer=_init) as p:
        rows = p.map(bound_case, jobs)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


if __name__ == "__main__":
    main(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
