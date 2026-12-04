"""MPC solve time versus network size and number of tenants (synthetic Waxman graphs)."""
import time, itertools
import numpy as np, networkx as nx, pandas as pd
from . import config as C
from .mpc import MPC


class FakeNet:
    def __init__(self, n, T, K=4, seed=0):
        rng = np.random.default_rng(seed)
        G = nx.waxman_graph(n, beta=0.4, alpha=0.25, seed=seed)
        while not nx.is_connected(G):
            seed += 1; G = nx.waxman_graph(n, beta=0.4, alpha=0.25, seed=seed)
        pos = nx.get_node_attributes(G, "pos")
        for u, v in G.edges: G[u][v]["d"] = 1 + 30 * np.hypot(*(np.array(pos[u]) - pos[v]))
        arcs = [(u, v) for u, v in G.edges] + [(v, u) for u, v in G.edges]
        idx = {a: i for i, a in enumerate(arcs)}
        self.n_arcs = len(arcs); self.n_links = G.number_of_edges()
        self.A = np.zeros((T, K, self.n_arcs)); self.path_prop = np.ones((T, K)); self.site_idx = rng.integers(0, len(C.SITES), (T, K))
        self.valid = np.zeros((T, K), bool)
        for i in range(T):
            while True:
                s, t = rng.choice(n, 2, replace=False)
                ps = list(itertools.islice(nx.shortest_simple_paths(G, s, t, weight="d"), K))
                if len(ps) >= 2: break
            for k, p in enumerate(ps):
                self.valid[i, k] = True
                for a in zip(p[:-1], p[1:]): self.A[i, k, idx[a]] = 1
                self.path_prop[i, k] = sum(G[a][b]["d"] for a, b in zip(p[:-1], p[1:]))
            self.path_prop[i, ~self.valid[i]] = 1e3


def time_case(n, T, reps=20, seed=0):
    net = FakeNet(n, T, seed=seed)
    w = np.ones(T)
    C.TENANT_WEIGHT_BAK = None
    m = MPC.__new__(MPC)
    m.net, m.N, m.use_tight, m.use_du, m.use_n1 = net, C.MPC_N, True, True, False
    m.w = w; m.A = net.A; m.stretch = net.path_prop / net.path_prop[:, :1] - 1; m.site_idx = net.site_idx
    m.nS = len(C.SITES); m.Ssite = np.zeros((T, 4, m.nS))
    for i in range(T):
        for k in range(4): m.Ssite[i, k, net.site_idx[i, k]] = 1
    m.U = None
    rng = np.random.default_rng(seed)
    N = C.MPC_N
    cap = np.full((net.n_arcs, N), 10.0)
    lam0 = rng.uniform(0.5, 2.0, T)
    U0 = np.zeros((T, 4)); U0[:, 0] = 1
    times = []
    for r in range(reps + 3):
        lam = np.repeat((lam0 * (1 + 0.05 * rng.normal(size=T)))[:, None], N, 1)
        P = dict(lam=lam, bg=rng.uniform(0, 1.5, net.n_arcs), cap=cap, sig_lam=0.05 * lam, sig_bg=np.full(net.n_arcs, 0.05),
                 U0=U0, ell=rng.uniform(0, 1, (T, 4, N)) * net.valid[:, :, None] + 50 * (~net.valid)[:, :, None],
                 cap_sh=np.full((m.nS, N), 50.0), cap_t=np.full((T, m.nS, N), 20.0))
        t0 = time.perf_counter(); U, _ = m.solve(P, net.valid); dt = time.perf_counter() - t0
        U0 = U[:, :, 0]
        if r >= 3: times.append(dt)
    return dict(nodes=n, links=net.n_links, tenants=T, mean_ms=1000 * np.mean(times), p95_ms=1000 * np.percentile(times, 95))


def main():
    rows = [time_case(n, T) for n in (11, 30, 60, 100) for T in (3, 10, 30, 100)]
    df = pd.DataFrame(rows); df.round(2).to_csv("results/tables/v3_solve_time_scaling.csv", index=False); print(df.round(2))


if __name__ == "__main__":
    main()
