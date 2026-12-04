"""
Experiment driver: scenarios x seeds x methods, with common random numbers
(every method sees the same impairments, demand and noise for a given seed).
Writes one row of metrics per run to results/raw/runs.csv and time series of
seed 0 of each scenario to results/raw/ts_<scenario>_<method>.npz.
"""
import csv
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from . import config as C
from .failures import SCENARIOS, generate
from .predictor import Predictor, features_at
from .sim import Simulation, METHODS, ABLATIONS, V2
from .topology import Network

TEST_SEED0 = 50_000
_NET = None
_PRED = None


def target_links(net):
    """Physical links on the tenants' primary paths (where a failure matters)."""
    return sorted(set(np.where(net.A_link[:, 0, :].max(0) > 0)[0].tolist()))


def precompute_risk(pred, imp):
    n_steps = imp.up.shape[0]
    ctrl = list(range(0, n_steps, C.STEPS_PER_CTRL))
    L = imp.up.shape[1]
    P = np.zeros((len(ctrl), L)); S = np.zeros_like(P)
    idx = [j for j, s in enumerate(ctrl) if s >= 20]
    F = np.vstack([features_at(imp.per, imp.capf, imp.up, ctrl[j]) for j in idx])
    p, sg = pred.predict(F)
    P[idx] = p.reshape(len(idx), L); S[idx] = sg.reshape(len(idx), L)
    for j in idx:
        P[j][~imp.up[ctrl[j]]] = 1.0     # a down link is certainly 'failed'
    return dict(p=P, sigma=S)


def event_window(imp, scenario):
    if not imp.events:
        return C.WARMUP, C.T_SIM
    ev = imp.events[0]
    return max(C.WARMUP, ev["onset"]), min(C.T_SIM, ev["end"] + 30.0)


def metrics(res, imp, scenario, method, seed):
    s0 = int(C.WARMUP / C.DT)
    a, b = event_window(imp, scenario)
    wa, wb = int(a / C.DT), int(b / C.DT)
    off, dv = res["off"], res["deliv"]
    row = dict(scenario=scenario, method=method, seed=seed,
               ev_link=imp.events[0]["link"] if imp.events else -1, win_start=a, win_end=b)
    lost = off - dv
    row["loss_total"] = lost[:, s0:].sum() / off[:, s0:].sum()
    row["loss_window"] = lost[:, wa:wb].sum() / off[:, wa:wb].sum()
    for i, t in enumerate(C.TENANTS):
        row[f"loss_window_{t}"] = lost[i, wa:wb].sum() / off[i, wa:wb].sum()
        d = res["delay"][i, wa:wb]
        row[f"p95_delay_{t}"] = np.nanpercentile(d, 95) if np.isfinite(d).any() else np.nan
        # SLA violation: step loss > 1 % or delay > 40 ms (computed over 1 s bins)
        nb = (wb - wa) // 20
        li = lost[i, wa:wa + nb * 20].reshape(nb, 20).sum(1) / off[i, wa:wa + nb * 20].reshape(nb, 20).sum(1)
        di = np.nanmax(np.nan_to_num(d[:nb * 20], nan=999).reshape(nb, 20), 1)
        row[f"sla_viol_{t}"] = np.mean((li > 0.01) | (di > 40.0))
    d_all = res["delay"][:, wa:wb]
    row["p95_delay"] = np.nanpercentile(d_all, 95)
    names = ["down", "per", "link_overflow", "vnf_overflow"]
    for ci, n in enumerate(names):
        row[f"lostGb_{n}"] = res["cause"][ci][:, wa:wb].sum()
    row["lostGb_window"] = lost[:, wa:wb].sum()
    row["bg_lostGb_window"] = res["bg_lost"][wa:wb].sum()
    row["site_moved_win"] = res["site_moved"][:, wa:wb].sum()          # Gbps-events: loss = this x T_state (Gb)
    row["site_moved_win_A"] = res["site_moved"][0, wa:wb].sum()
    row["site_moved_total"] = res["site_moved"][:, s0:].sum()
    row["offGb_window"] = off[:, wa:wb].sum(); row["offGb_window_A"] = off[0, wa:wb].sum()
    row["lostGb_window_A"] = lost[0, wa:wb].sum()
    row["lostGb_window_incl_bg"] = row["lostGb_window"] + row["bg_lostGb_window"]
    w = np.array([C.TENANT_WEIGHT[t] for t in C.TENANTS])[:, None]
    row["wloss_window"] = (w * lost[:, wa:wb]).sum() / (w * off[:, wa:wb]).sum()
    row["churn_Gb"] = res["churn"][s0:].sum() * 1.0       # Gbps moved, summed over changes
    row["n_changes"] = int((res["churn"][s0:] > 0.05).sum())
    row["offprimary_Gb"] = res["offprim"][s0:].sum()
    row["replica_seconds"] = res["replicas"][s0:].sum() * C.DT
    st = res["solve_times"]
    row["solve_ms_mean"] = st.mean() * 1000 if len(st) else np.nan
    row["solve_ms_p95"] = np.percentile(st, 95) * 1000 if len(st) else np.nan
    row["activations"] = res["n_activations"]
    return row


def _init(pred_path):
    global _NET, _PRED
    _NET = Network()
    _PRED = Predictor.load(pred_path)


def run_case(args):
    scenario, seed, methods, record, opts = args
    net = _NET
    if (opts or {}).get("realtm"):
        from .realtm import apply_background
        apply_background(net)
    n_steps = int(C.T_SIM / C.DT)
    rng = np.random.default_rng(seed)
    from . import failures as _F
    _F.PROFILE.update((opts or {}).get("profile", {}))
    imp = generate(scenario, net.n_links, n_steps, rng, target_links(net))
    risk = precompute_risk(_PRED, imp)
    rows = []
    for m in methods:
        sim = Simulation(net, imp, m, seed, risk=risk, opts=opts)
        res = sim.run(record_ts=record)
        r = metrics(res, imp, scenario, m, seed)
        for k, v in (opts or {}).items():
            r[k] = str(v) if isinstance(v, (tuple, list, dict)) else v
        rows.append(r)
        if record:
            np.savez_compressed(f"results/raw/ts_{scenario}_{m}.npz",
                                **{k: v for k, v in res["ts"].items()},
                                off=res["off"], deliv=res["deliv"], delay=res["delay"],
                                risk_p=risk["p"], up=imp.up, per=imp.per, capf=imp.capf,
                                events=np.array([imp.events[0]["onset"], imp.events[0]["cut"] or -1,
                                                 imp.events[0]["end"], imp.events[0]["link"]]) if imp.events else np.array([]))
    return rows


def main(n_seeds=30, workers=2, out="results/raw/runs.csv", scenarios=None, methods=None, opts=None,
         record_first=True):
    scenarios = scenarios or SCENARIOS
    methods = methods or (METHODS + ABLATIONS)
    jobs = []
    for sc in scenarios:
        for k in range(n_seeds):
            seed = TEST_SEED0 + 1000 * SCENARIOS.index(sc) + k
            jobs.append((sc, seed, methods, record_first and k == 0, opts))
    t0 = time.time()
    rows = []
    writer, fh, keys = None, None, None
    with Pool(workers, initializer=_init, initargs=("models/predictor.pkl",)) as pool:
        for n, r in enumerate(pool.imap_unordered(run_case, jobs)):
            rows += r
            if writer is None:
                keys = list(r[0].keys())
                new = not os.path.exists(out)
                fh = open(out, "a", newline="")
                writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
                if new:
                    writer.writeheader()
            writer.writerows(r); fh.flush()     # incremental: results survive an interruption
            if (n + 1) % 10 == 0 or n + 1 == len(jobs):
                print(f"{n+1}/{len(jobs)} cases  [{time.time()-t0:.0f}s]", flush=True)
    if fh:
        fh.close()
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    main(n_seeds=n)
