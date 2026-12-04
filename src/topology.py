"""
Network model: Abilene backbone used as the SRv6 domain.

* 11 SRv6 routers, 14 bidirectional links (28 directed arcs), 10 Gbps each.
* Propagation delays from great-circle distances (approx.).
* Each tenant has K candidate SRv6 segment lists (paths) ingress -> egress.
  Every path traverses one edge-DC site where that tenant's service chain
  instance (FW, DPI shared; NAT, LB per tenant) is hosted, exactly like the
  SID list in the architecture diagram (Ingress, FW, DPI, NAT_x, LB_x, Egress).
* Background (non-tenant) traffic follows IGP shortest paths.
"""
import itertools
import networkx as nx
import numpy as np
from . import config as C

NODES = ["STTL", "SNVA", "LOSA", "DNVR", "KSCY", "HSTN",
         "IPLS", "ATLA", "CHIN", "NYCM", "WASH"]
LINKS = [  # (u, v, one-way propagation delay in ms)
    ("STTL", "SNVA", 6.5), ("STTL", "DNVR", 8.2), ("SNVA", "LOSA", 2.7),
    ("SNVA", "DNVR", 7.6), ("LOSA", "HSTN", 11.0), ("DNVR", "KSCY", 4.5),
    ("KSCY", "HSTN", 5.9), ("KSCY", "IPLS", 5.6), ("HSTN", "ATLA", 5.7),
    ("IPLS", "ATLA", 5.5), ("IPLS", "CHIN", 2.2), ("CHIN", "NYCM", 8.4),
    ("NYCM", "WASH", 2.4), ("ATLA", "WASH", 6.4),
]

if C.TOPO == "nsfnet":
    # NSFNET T1 backbone, 14 nodes / 21 links; delays from great-circle distance x 1.2 at 200 km/ms
    _COORD = {"SEA": (47.6, -122.3), "PAL": (37.4, -122.1), "SDG": (32.7, -117.2), "SLC": (40.8, -111.9),
              "BOU": (40.0, -105.3), "HOU": (29.8, -95.4), "LIN": (40.8, -96.7), "CHA": (40.1, -88.2),
              "PIT": (40.4, -80.0), "ATL": (33.7, -84.4), "ANN": (42.3, -83.7), "ITH": (42.4, -76.5),
              "PRI": (40.3, -74.7), "CPK": (39.0, -76.9)}
    NODES = list(_COORD)
    _E = [(1, 2), (1, 3), (1, 8), (2, 3), (2, 4), (3, 6), (4, 5), (4, 11), (5, 6), (5, 7), (6, 10), (6, 14),
          (7, 8), (8, 9), (9, 10), (9, 12), (9, 13), (11, 12), (11, 13), (12, 14), (13, 14)]

    def _gc(a, b):
        import math
        (la1, lo1), (la2, lo2) = _COORD[a], _COORD[b]
        p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
        return 6371 * math.acos(min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)))
    LINKS = [(NODES[a - 1], NODES[b - 1], round(_gc(NODES[a - 1], NODES[b - 1]) * 1.2 / 200, 1)) for a, b in _E]


class Network:
    def __init__(self, bg_scale=1.0, seed=0):
        self.G = nx.Graph()
        for u, v, d in LINKS:
            self.G.add_edge(u, v, delay=d)
        # directed arcs; arc i and its reverse share the same physical link index
        self.arcs = []
        self.arc_link = []
        for li, (u, v, d) in enumerate(LINKS):
            self.arcs += [(u, v), (v, u)]
            self.arc_link += [li, li]
        self.arc_index = {a: i for i, a in enumerate(self.arcs)}
        self.arc_link = np.array(self.arc_link)
        self.n_arcs = len(self.arcs)
        self.n_links = len(LINKS)
        self.arc_delay = np.array([self.G[u][v]["delay"] for u, v in self.arcs])
        self.cap = np.full(self.n_arcs, C.LINK_CAP)
        self.buffer = self.cap * C.BUFFER_MS / 1000.0          # Gb
        self._build_tenant_paths()
        self._build_background(bg_scale, seed)

    # ------------------------------------------------------------ helpers
    def path_arcs(self, nodes):
        return [self.arc_index[(a, b)] for a, b in zip(nodes[:-1], nodes[1:])]

    def path_delay(self, nodes):
        return sum(self.G[a][b]["delay"] for a, b in zip(nodes[:-1], nodes[1:]))

    # ------------------------------------------------------------ tenant candidate paths
    def _build_tenant_paths(self):
        """K diverse candidate paths per tenant, each with a hosting site."""
        self.paths = {}       # tenant -> list of node lists
        self.path_site = {}   # tenant -> list of site names
        self.primary_site = {}
        for t in C.TENANTS:
            src = C.TENANT_INGRESS[t]
            gen = nx.shortest_simple_paths(self.G, src, C.TENANT_EGRESS[t], weight="delay")
            cands = []
            dmin = None
            for p in itertools.islice(gen, 40):
                if not any(s in p for s in C.SITES):
                    continue
                d = self.path_delay(p)
                dmin = d if dmin is None else dmin
                if d <= C.MAX_STRETCH * dmin:
                    cands.append(p)
            # greedy diversity: start with shortest, then add the path sharing fewest links
            chosen = [cands[0]]
            while len(chosen) < C.K_PATHS and len(chosen) < len(cands):
                used = set()
                for p in chosen:
                    used |= {frozenset(e) for e in zip(p[:-1], p[1:])}
                best, best_score = None, None
                for p in cands:
                    if p in chosen:
                        continue
                    edges = {frozenset(e) for e in zip(p[:-1], p[1:])}
                    score = (len(edges & used), self.path_delay(p))
                    if best_score is None or score < best_score:
                        best, best_score = p, score
                chosen.append(best)
            self.paths[t] = chosen
            prim_site = [s for s in chosen[0] if s in C.SITES][0]
            self.primary_site[t] = prim_site
            sites = []
            for p in chosen:
                on = [s for s in p if s in C.SITES]
                if prim_site in on:
                    sites.append(prim_site)
                else:
                    sites.append(on[0])
            self.path_site[t] = sites
        # incidence tensor A[t, k, arc]
        nT, K = len(C.TENANTS), C.K_PATHS
        self.A = np.zeros((nT, K, self.n_arcs))
        self.path_prop = np.zeros((nT, K))
        self.site_idx = np.zeros((nT, K), dtype=int)
        self.path_valid = np.zeros((nT, K), dtype=bool)   # a tenant may have fewer than K candidates
        for i, t in enumerate(C.TENANTS):
            self.path_prop[i] = 1e3
            for k, p in enumerate(self.paths[t]):
                self.path_valid[i, k] = True
                self.A[i, k, self.path_arcs(p)] = 1.0
                self.path_prop[i, k] = self.path_delay(p)
                self.site_idx[i, k] = C.SITES.index(self.path_site[t][k])
        # physical-link incidence (for risk: a link failure kills both directions)
        self.A_link = np.zeros((nT, K, self.n_links))
        for li in range(self.n_links):
            self.A_link[:, :, li] = self.A[:, :, self.arc_link == li].max(axis=2)

    # ------------------------------------------------------------ background traffic
    def _build_background(self, bg_scale, seed):
        """Gravity-model cross traffic between all PE pairs, IGP shortest path routing."""
        rng = np.random.default_rng(1234)          # fixed matrix, independent of run seed
        pop = rng.uniform(0.5, 1.5, len(NODES))
        self.bg_pairs = []
        demand = []
        for a, b in itertools.permutations(range(len(NODES)), 2):
            self.bg_pairs.append((NODES[a], NODES[b]))
            demand.append(pop[a] * pop[b])
        demand = np.array(demand)
        load = self.route_background(demand, failed_links=set())
        # scale so that the busiest arc carries BG_MAX_ARC Gbps of background
        self.bg_demand = demand * (C.BG_MAX_ARC / load.max()) * bg_scale

    def route_background(self, demand, failed_links):
        G = self.G.copy()
        for li in failed_links:
            u, v, _ = LINKS[li]
            if G.has_edge(u, v):
                G.remove_edge(u, v)
        load = np.zeros(self.n_arcs)
        sp = dict(nx.all_pairs_dijkstra_path(G, weight="delay"))
        for (a, b), d in zip(self.bg_pairs, demand):
            if b not in sp.get(a, {}):
                continue  # disconnected: dropped (not counted in tenant metrics)
            load[self.path_arcs(sp[a][b])] += d
        return load

    def bg_cont(self):
        """IGP-rerouted background for each single-link contingency (cached), shape (L, arcs)."""
        if not hasattr(self, "_bg_cont"):
            self._bg_cont = np.array([self.route_background(self.bg_demand, {c}) for c in range(self.n_links)])
        return self._bg_cont

    def describe(self):
        lines = []
        for t in C.TENANTS:
            for k, p in enumerate(self.paths[t]):
                lines.append(f"{t} path{k}: {'-'.join(p)} site={self.path_site[t][k]} "
                             f"delay={self.path_delay(p):.1f} ms")
        return "\n".join(lines)


if __name__ == "__main__":
    net = Network()
    print(net.describe())
    load = net.route_background(net.bg_demand, set())
    for i, a in enumerate(net.arcs):
        print(a, round(load[i], 2))
