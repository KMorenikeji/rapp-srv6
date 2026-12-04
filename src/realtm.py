"""Traffic driven by measured Abilene traffic matrices (Zhang, 2004).

Each run k uses one measured 5-min snapshot n_k and the next one, n_k + 1, and interpolates
linearly between them over the run. Tenant demand = nominal demand x (OD volume / mean OD volume
over the four weeks), clipped to [0.4, 1.8] to remove single-transfer spikes (up to 9.7x).
Background = the measured mean OD pattern, scaled so that the busiest arc carries BG_MAX_ARC at
the mean total, times the snapshot's total volume / mean total (clipped to [0.5, 1.8]).
Sub-5-min variation keeps the synthetic AR(1) term of the default model."""
import json, os
import numpy as np
from . import config as C
from .topology import NODES

_D = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "abilene_tm_samples.json")))
_S = np.array(_D["samples"])
CLIP_T = (0.4, 1.8)
CLIP_G = (0.5, 1.8)


def apply_background(net):
    if getattr(net, "_realtm", False):
        return
    frac = np.array(_D["bg_mean_frac_e4"], float).reshape(11, 11) / 1e4
    dem = np.array([frac[NODES.index(a), NODES.index(b)] for a, b in net.bg_pairs])
    load = net.route_background(dem, failed_links=set())
    net.bg_demand = dem * (C.BG_MAX_ARC / load.max())
    if hasattr(net, "_bg_cont"):
        del net._bg_cont
    net._realtm = True


def tenant_and_bg(k, t, rng, load=1.0):
    row = _S[k % len(_S)]
    x = t / t[-1]
    r0, r1 = np.clip(row[1:4], *CLIP_T), np.clip(row[4:7], *CLIP_T)
    g0, g1 = np.clip(row[7], *CLIP_G), np.clip(row[8], *CLIP_G)
    n = len(t); T = len(C.TENANTS)
    lam = np.zeros((T, n))
    for i, ten in enumerate(C.TENANTS):
        ar = np.zeros(n); e = rng.normal(0, 0.03, n)
        for s in range(1, n):
            ar[s] = 0.995 * ar[s - 1] + e[s]
        lam[i] = load * C.TENANT_DEMAND[ten] * (r0[i] + (r1[i] - r0[i]) * x) * np.exp(np.clip(ar, -0.3, 0.3))
    bg = (g0 + (g1 - g0) * x) * np.exp(rng.normal(0, 0.03, n))
    return lam, bg
