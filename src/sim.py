"""
Discrete-time fluid simulator of the multi-tenant SRv6 network with container VNFs.

Per step (DT = 50 ms):
 1. exogenous link state (up, packet error rate, capacity factor)
 2. failure detection: BFD (stochastic: 3 consecutive missed 15 ms probes) and OSPF (dead interval)
 3. control: method-specific (OSPF / FRR / threshold / L2 split / RAPP + ablations)
 4. link fluid queues: q <- clip(q + (load - c) dt, 0, B); overflow is dropped
 5. VNF pools (shared FW+DPI per site, NAT+LB per tenant per site): same fluid queue with
    capacity = ready replicas x per-replica rate
 6. Kubernetes: HPA every 15 s (CPU-capped utilisation, scale-down stabilisation), pods
    become ready after a random 3-8 s start-up; RAPP adds risk-driven pre-scaling floors
 7. accounting: per-tenant offered, delivered, loss by cause, delay, churn, replica-seconds

Approximation: downstream link loads use offered (not thinned) traffic, the usual fluid
simplification; path delivery = product of per-hop survival fractions.
"""
import time
import numpy as np
from . import config as C
from .mpc import MPC, project_simplex_masked

METHODS = ["OSPF", "FRR", "THR", "L2", "RAPP"]
ABLATIONS = ["RAPP-noPred", "RAPP-noK8s", "RAPP-noTight", "RAPP-noDU", "RAPP-oracle"]
# v2: improvements and stronger / fairer baselines
#   FRR-PS   : FRR + predictor-driven K8s pre-scaling of the FRR backup site (no MPC)
#   FRR-prio, L2-prio : baselines with the same tenant-priority data plane as RAPP+
#   RAPP+WS  : RAPP + warm standby (pods provisioned for the worst single-link contingency)
#   RAPP+    : RAPP + warm standby + tenant priority at congested links / shared pools
#   RAPP+N1  : RAPP+ with the N-1 contingency term in the MPC
V2 = ["FRR-PS", "FRR-prio", "L2-prio", "RAPP+WS", "RAPP+", "RAPP+N1"]


class Pools:
    """Kubernetes-managed VNF pools."""

    def __init__(self, net, rng, init_load_sh, init_load_t, pod_start=C.POD_START):
        self.pod_start = tuple(pod_start)
        self.nS = len(C.SITES)
        self.T = len(C.TENANTS)
        self.rng = rng
        need = lambda load, mu: np.maximum(C.MIN_REPLICAS, np.ceil(load / (mu * C.HPA_TARGET)))
        self.ready_sh = need(init_load_sh, C.MU_SHARED)
        self.ready_t = need(init_load_t, C.MU_TENANT)
        self.pend = []           # list of (ready_time, kind, idx) ; kind 0 shared (s), 1 tenant (i, s)
        self.hist_sh = []        # utilisation history for HPA window
        self.hist_t = []
        self.desired_hist_sh = []
        self.desired_hist_t = []
        self.floor_sh = np.zeros(self.nS)
        self.floor_t = np.zeros((self.T, self.nS))
        self.floor_exp_sh = np.zeros(self.nS)
        self.floor_exp_t = np.zeros((self.T, self.nS))
        self.qsh = np.zeros(self.nS)
        self.qt = np.zeros((self.T, self.nS))

    def cap_sh(self):
        return self.ready_sh * C.MU_SHARED

    def cap_t(self):
        return self.ready_t * C.MU_TENANT

    def n_pending(self):
        psh = np.zeros(self.nS); pt = np.zeros((self.T, self.nS))
        for (_, kind, idx) in self.pend:
            if kind == 0:
                psh[idx] += 1
            else:
                pt[idx] += 1
        return psh, pt

    def cap_forecast(self, now, N):
        """Ready capacity expected at each horizon step (pending pods assumed ready at their
        worst-case start-up time, the controller does not know the random draw)."""
        csh = np.repeat(self.cap_sh()[:, None], N, 1)
        ct = np.repeat(self.cap_t()[:, :, None], N, 2)
        for (rt, kind, idx) in self.pend:
            eta = rt - now
            j0 = int(np.ceil(max(eta, 0) / C.CTRL_PERIOD))
            if j0 < N:
                if kind == 0:
                    csh[idx, j0:] += C.MU_SHARED
                else:
                    ct[idx][j0:] += C.MU_TENANT
        return csh, ct

    def _launch(self, now, kind, idx, n):
        for _ in range(int(n)):
            self.pend.append((now + self.rng.uniform(*self.pod_start), kind, idx))

    def step_ready(self, now):
        keep = []
        for (rt, kind, idx) in self.pend:
            if rt <= now:
                if kind == 0:
                    self.ready_sh[idx] += 1
                else:
                    self.ready_t[idx] += 1
            else:
                keep.append((rt, kind, idx))
        self.pend = keep

    def record(self, arr_sh, arr_t):
        self.hist_sh.append(np.minimum(1.0, arr_sh / np.maximum(self.cap_sh(), 1e-9)))
        self.hist_t.append(np.minimum(1.0, arr_t / np.maximum(self.cap_t(), 1e-9)))
        w = int(C.HPA_WINDOW / C.DT)
        if len(self.hist_sh) > w:
            self.hist_sh.pop(0); self.hist_t.pop(0)

    def set_floor(self, now, floor_sh, floor_t):
        upd = floor_sh > 0
        self.floor_sh[upd] = np.maximum(self.floor_sh[upd] * (self.floor_exp_sh[upd] > now), floor_sh[upd])
        self.floor_exp_sh[upd] = now + C.PRESCALE_HOLD
        upd = floor_t > 0
        self.floor_t[upd] = np.maximum(self.floor_t[upd] * (self.floor_exp_t[upd] > now), floor_t[upd])
        self.floor_exp_t[upd] = now + C.PRESCALE_HOLD
        self._reconcile(now, use_hpa=False)

    def hpa(self, now):
        self._reconcile(now, use_hpa=True)

    def _reconcile(self, now, use_hpa):
        psh, pt = self.n_pending()
        cur_sh, cur_t = self.ready_sh + psh, self.ready_t + pt
        if use_hpa:
            u_sh = np.mean(self.hist_sh, 0); u_t = np.mean(self.hist_t, 0)
            d_sh = np.maximum(C.MIN_REPLICAS, np.ceil(self.ready_sh * u_sh / C.HPA_TARGET - 1e-9))
            d_t = np.maximum(C.MIN_REPLICAS, np.ceil(self.ready_t * u_t / C.HPA_TARGET - 1e-9))
            # scale-up limit: max(4 pods, 100 %) per period
            d_sh = np.minimum(d_sh, np.maximum(cur_sh + 4, 2 * cur_sh))
            d_t = np.minimum(d_t, np.maximum(cur_t + 4, 2 * cur_t))
            self.desired_hist_sh.append((now, d_sh)); self.desired_hist_t.append((now, d_t))
            self.desired_hist_sh = [x for x in self.desired_hist_sh if x[0] > now - C.HPA_SCALE_DOWN_STAB]
            self.desired_hist_t = [x for x in self.desired_hist_t if x[0] > now - C.HPA_SCALE_DOWN_STAB]
            stab_sh = np.max([x[1] for x in self.desired_hist_sh], 0)
            stab_t = np.max([x[1] for x in self.desired_hist_t], 0)
        else:
            stab_sh, stab_t = cur_sh, cur_t
        tgt_sh = np.maximum(stab_sh, self.floor_sh * (self.floor_exp_sh > now))
        tgt_t = np.maximum(stab_t, self.floor_t * (self.floor_exp_t > now))
        # scale up
        for s in np.where(tgt_sh > cur_sh)[0]:
            self._launch(now, 0, s, tgt_sh[s] - cur_sh[s])
        for (i, s) in zip(*np.where(tgt_t > cur_t)):
            self._launch(now, 1, (i, s), tgt_t[i, s] - cur_t[i, s])
        # scale down (only ready pods, never below 1)
        if use_hpa:
            dn = (tgt_sh < cur_sh)
            self.ready_sh[dn] = np.maximum(C.MIN_REPLICAS, np.minimum(self.ready_sh[dn], tgt_sh[dn]))
            dn = (tgt_t < cur_t)
            self.ready_t[dn] = np.maximum(C.MIN_REPLICAS, np.minimum(self.ready_t[dn], tgt_t[dn]))

    def total(self):
        psh, pt = self.n_pending()
        return self.ready_sh.sum() + self.ready_t.sum() + psh.sum() + pt.sum()


class Simulation:
    def __init__(self, net, imp, method, seed, risk=None, opts=None):
        """
        net  : topology.Network
        imp  : failures.Impairments
        method : one of METHODS + ABLATIONS
        risk : dict with precomputed predictor outputs {'p': (n_ctrl, L), 'sigma': (n_ctrl, L)}
        """
        self.net, self.imp, self.method = net, imp, method
        self.opts = opts or {}
        self.n_steps = imp.up.shape[0]
        self.T, self.K = len(C.TENANTS), C.K_PATHS
        self.rng = np.random.default_rng(seed)           # same seed -> same demand/noise for all methods
        self.pod_rng = np.random.default_rng(seed + 777)
        self.risk = risk
        self.seed_k = seed % 1000
        self._demand()
        base = "RAPP" if method.startswith("RAPP") else method.split("-")[0]
        self.base = base
        self.flags = dict(pred=True, k8s=True, tight=True, du=True, oracle=False,
                          ws=False, prio=False, n1=False, ps=False)
        if method in ("RAPP+WS", "RAPP+", "RAPP+N1"): self.flags["ws"] = True
        if method in ("RAPP+", "RAPP+N1", "FRR-prio", "L2-prio"): self.flags["prio"] = True
        if method == "RAPP+N1": self.flags["n1"] = True
        if method == "FRR-PS": self.flags["ps"] = True
        if "tight" in self.opts: self.flags["tight"] = bool(self.opts["tight"])
        if method == "RAPP-noPred": self.flags["pred"] = False
        if method == "RAPP-noK8s": self.flags["k8s"] = False
        if method == "RAPP-noTight": self.flags["tight"] = False
        if method == "RAPP-noDU": self.flags["du"] = False
        if method == "RAPP-oracle": self.flags["oracle"] = True
        self.pred_noise = self.opts.get("pred_noise", 0.0)
        self.mpc = MPC(net, use_tight=self.flags["tight"], use_du=self.flags["du"],
                       use_n1=self.flags["n1"]) if base == "RAPP" else None
        self.l2 = MPC(net, use_tight=False, use_du=False, horizon=1) if base == "L2" else None

    # ---------------------------------------------------------------- exogenous traffic
    def _demand(self):
        n = self.n_steps
        t = np.arange(n) * C.DT
        lam = np.zeros((self.T, n))
        for i, ten in enumerate(C.TENANTS):
            ph = self.rng.uniform(0, 2 * np.pi)
            ar = np.zeros(n); e = self.rng.normal(0, 0.03, n)
            for s in range(1, n):
                ar[s] = 0.995 * ar[s - 1] + e[s]
            lam[i] = self.opts.get("load", 1.0) * C.TENANT_DEMAND[ten] * (1 + 0.08 * np.sin(2 * np.pi * t / 120 + ph)) * np.exp(np.clip(ar, -0.3, 0.3))
        self.lam = lam
        ph = self.rng.uniform(0, 2 * np.pi)
        self.bg_mult = (1 + 0.1 * np.sin(2 * np.pi * t / 90 + ph)) * np.exp(self.rng.normal(0, 0.03, n))
        if self.opts.get("realtm"):
            from .realtm import tenant_and_bg
            self.lam, self.bg_mult = tenant_and_bg(self.seed_k, t, self.rng, self.opts.get("load", 1.0))

    # ---------------------------------------------------------------- helpers
    def _path_links_ok(self, link_ok):
        """mask[i,k] = all physical links of path k usable."""
        bad = (~link_ok).astype(float)
        return ((self.net.A_link * bad[None, None, :]).sum(2) == 0) & self.net.path_valid

    def _best_path(self, i, link_ok):
        ok = self._path_links_ok(link_ok)[i]
        if not ok.any():
            return 0
        return int(np.where(ok)[0][0])          # candidate paths are ordered by preference (delay)

    def _frr(self, U, bfd_up):
        """Local repair: move share from paths through BFD-down links to the best surviving path."""
        mask = self._path_links_ok(bfd_up)
        for i in range(self.T):
            dead = ~mask[i]
            if (U[i, dead] > 0).any() and mask[i].any():
                moved = U[i, dead].sum()
                U[i, dead] = 0
                U[i, int(np.where(mask[i])[0][0])] += moved
        return U, mask

    def _risk_now(self, c_idx, s):
        """Risk vector p (links) and sigma at control index c_idx."""
        L = self.net.n_links
        if not self.flags["pred"]:
            return np.zeros(L), np.zeros(L)
        if self.flags["oracle"]:
            h = int(C.PRED_HORIZON / C.DT)
            fut = self.imp.up[s + 1:s + 1 + h]
            p = np.where((~fut).any(0) & self.imp.up[s], 0.95, 0.01)
            return p, np.full(L, 0.01)
        p = self.risk["p"][c_idx].copy(); sg = self.risk["sigma"][c_idx].copy()
        if self.pred_noise > 0:
            z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
            z += self.rng.normal(0, self.pred_noise, L)
            p = 1 / (1 + np.exp(-z))
        return p, sg

    # ---------------------------------------------------------------- main loop
    def run(self, record_ts=False):
        net, imp = self.net, self.imp
        T, K, nA, L = self.T, self.K, net.n_arcs, net.n_links
        nS = len(C.SITES)
        A, Aln = net.A, net.A_link
        al = net.arc_link
        site = net.site_idx
        Ssite = np.zeros((T, K, nS))
        for i in range(T):
            for k in range(K):
                Ssite[i, k, site[i, k]] = 1
        # ------------- state
        U = np.zeros((T, K)); U[:, 0] = 1.0
        bfd_up = np.ones(L, bool); bfd_down_t = np.full(L, -1e9)
        igp_up = np.ones(L, bool)
        down_since = np.full(L, np.nan); up_since = np.zeros(L)
        q = np.zeros(nA)
        bg_failed = frozenset()
        bg_load = net.route_background(net.bg_demand, set())
        bg_pending = None
        risk_hold = np.zeros(L)
        thr_count = np.zeros(L); thr_active = np.zeros(T, bool); thr_link = -np.ones(T, int)
        thr_healthy_since = np.zeros(T); n_activations = 0
        mig = dict(state=np.zeros(T, int), link=-np.ones(T, int), k=np.zeros(T, int), since=np.zeros(T))
        lam_hat = self.lam[:, 0].copy(); trend = np.zeros(T); res_var = np.full(T, 0.01)
        # initial routing for L2 / RAPP
        if self.base in ("L2", "RAPP"):
            U = self._optimise(U, 0, 0, bfd_up, bg_load, None, init=True)
        # pools sized to the initial routing
        init_sh = np.einsum("tk,tks->s", self.lam[:, :1] * U, Ssite)
        init_t = np.einsum("tk,tks->ts", self.lam[:, :1] * U, Ssite)
        self.pools = pools = Pools(net, self.pod_rng, init_sh, init_t, self.opts.get("pod_start", C.POD_START))
        # ------------- accounting
        nT = self.n_steps
        off = np.zeros((T, nT)); deliv = np.zeros((T, nT)); delay = np.full((T, nT), np.nan)
        cause = np.zeros((4, T, nT))         # down, per, link overflow, vnf overflow
        churn = np.zeros(nT); offprim = np.zeros(nT); replicas = np.zeros(nT); bg_lost = np.zeros(nT)
        site_moved = np.zeros((T, nT))
        solve_times = []
        ts = {} if record_ts else None
        if record_ts:
            ts = dict(U=np.zeros((nT, T, K)), util=np.zeros((nT, nA)), rep_sh=np.zeros((nT, nS)),
                      rep_t=np.zeros((nT, T, nS)), risk=np.zeros((nT, L)), bfd=np.zeros((nT, L), bool))
        last_hpa = 0.0; last_l2 = -1e9; c_idx = -1
        frozen_U = U.copy()
        for s in range(nT):
            now = s * C.DT
            up, per, capf = imp.up[s], imp.per[s], imp.capf[s]
            # ---------------- detection
            # BFD: P(3 consecutive lost probes within this step)
            n_tx = C.DT / C.BFD_INTERVAL
            p_det = np.where(up, 1 - (1 - np.minimum(per, 1) ** C.BFD_MULT) ** n_tx, 1.0)
            newly = bfd_up & (self.rng.random(L) < p_det)
            bfd_up[newly] = False; bfd_down_t[newly] = now
            back = (~bfd_up) & up & (now - bfd_down_t >= C.BFD_HOLDDOWN) & (self.rng.random(L) > per)
            bfd_up[back] = True
            # OSPF
            went_down = up == False
            down_since = np.where(went_down & np.isnan(down_since), now, down_since)
            down_since = np.where(up, np.nan, down_since)
            up_since = np.where(up & (up_since < 0), now, up_since)
            up_since = np.where(~up, -1.0, up_since)
            igp_down_now = (~up) & (now - np.nan_to_num(down_since, nan=now) >= C.OSPF_DEAD + C.OSPF_SPF_FIB)
            igp_back = up & (up_since >= 0) & (now - up_since >= 5.0)
            igp_up = np.where(igp_down_now, False, np.where(igp_back, True, igp_up))
            # background traffic follows IGP
            fl = frozenset(np.where(~igp_up)[0].tolist())
            if fl != bg_failed:
                bg_failed = fl
                bg_load = net.route_background(net.bg_demand, set(fl))
            bg_now = bg_load * self.bg_mult[s]
            # demand estimate (Holt) every control period
            lam_s = self.lam[:, s]
            Uprev = U.copy()
            # ---------------- control
            if self.base == "OSPF":
                for i in range(T):
                    k = self._best_path(i, igp_up)
                    U[i] = 0; U[i, k] = 1
            else:
                U, bmask = self._frr(U, bfd_up)          # data-plane FRR floor (all BFD methods)
                if s % C.STEPS_PER_CTRL == 0:
                    c_idx += 1
                    a = 0.3
                    lvl = a * lam_s + (1 - a) * (lam_hat + trend)
                    trend = 0.1 * (lvl - lam_hat) + 0.9 * trend
                    res_var = 0.95 * res_var + 0.05 * (lam_s - lam_hat) ** 2
                    lam_hat = lvl
                    if self.base == "FRR":
                        # revert to the preferred path once its links are BFD-up again
                        for i in range(T):
                            k = self._best_path(i, bfd_up)
                            U[i] = 0; U[i, k] = 1
                        if self.flags["ps"]:
                            p, _ = self._risk_now(c_idx, s)
                            risk_hold = np.maximum(p, risk_hold * np.exp(-C.CTRL_PERIOD / C.RISK_HOLD))
                            risky = np.where((risk_hold > C.PRESCALE_P) & bfd_up)[0]
                            if len(risky):
                                nsh, nt = self._contingency_need(U, lam_hat, risky, bfd_up)
                                self._apply_floor(now, nsh, nt, C.PRESCALE_MARGIN)
                    elif self.base == "THR":
                        U, n_new = self._thr_step(U, c_idx, s, bfd_up, thr_count, thr_active, thr_link,
                                                   thr_healthy_since, now)
                        n_activations += n_new
                    elif self.base == "MIG":
                        p, _ = self._risk_now(c_idx, s)
                        risk_hold = np.maximum(p, risk_hold * np.exp(-C.CTRL_PERIOD / C.RISK_HOLD))
                        U, n_new = self._mig_step(U, now, risk_hold, bfd_up, lam_hat, bg_now, mig)
                        n_activations += n_new
                    elif self.base == "L2":
                        if now - last_l2 >= C.L2_PERIOD:
                            last_l2 = now
                            U = self._quantize(self._optimise(U, s, c_idx, bfd_up, bg_now, None), Uprev)
                    elif self.base == "RAPP":
                        p, sg = self._risk_now(c_idx, s)
                        risk_hold = np.maximum(p, risk_hold * np.exp(-C.CTRL_PERIOD / C.RISK_HOLD))
                        t0 = time.perf_counter()
                        U = self._optimise(U, s, c_idx, bfd_up, bg_now,
                                           dict(p=risk_hold, sigma=sg, lam_hat=lam_hat, trend=trend,
                                                sig=np.sqrt(res_var), now=now))
                        solve_times.append(time.perf_counter() - t0)
                        U = self._quantize(U, Uprev)
                        if self.flags["k8s"]:
                            self._prescale(now, U, risk_hold, bfd_up, lam_hat, bg_now)
                        if self.flags["ws"]:
                            used = np.where((np.einsum("tk,tkl->l", U, self.net.A_link) > 0) & bfd_up)[0]
                            nsh, nt = self._contingency_need(U, lam_hat, used, bfd_up)
                            self._apply_floor(now, nsh, nt, C.WS_MARGIN)
                U, _ = self._frr(U, bfd_up)
            # ---------------- data plane: links
            cap_eff = net.cap * capf[al] * up[al]
            load = bg_now + np.einsum("tk,tka->a", lam_s[:, None] * U, A)
            qn = q + (load - cap_eff) * C.DT
            buf = net.buffer
            over = np.maximum(0, qn - buf)
            q = np.clip(qn, 0, buf)
            q[~up[al]] = 0
            ov_frac = np.where(load > 0, over / np.maximum(load * C.DT, 1e-12), 0)
            ten_a = np.einsum("tk,tka->ta", lam_s[:, None] * U, A)                # (T, arcs)
            if self.flags["prio"]:
                xcls = np.zeros((3, nA))
                for i, t in enumerate(C.TENANTS):
                    xcls[C.PRIO_CLASS[t]] += ten_a[i]
                xcls[2] += bg_now
                rem = over.copy(); fcls = np.zeros((3, nA))
                for c in (2, 1, 0):                                             # drop lowest class first
                    vol = xcls[c] * C.DT
                    d = np.minimum(rem, vol); rem -= d
                    fcls[c] = np.where(vol > 0, d / np.maximum(vol, 1e-12), 0)
                ov_t = fcls[[C.PRIO_CLASS[t] for t in C.TENANTS]]               # (T, arcs)
                bg_lost[s] = (fcls[2] * bg_now).sum() * C.DT
            else:
                ov_t = np.repeat(ov_frac[None], T, 0)
                bg_lost[s] = (ov_frac * bg_now).sum() * C.DT
            per_a = np.minimum(per[al], 1)
            down_a = (~up[al]).astype(float)
            # path survival logs (T,K)
            eps = 1e-12
            lg_down = np.einsum("tka,a->tk", A, np.log(np.maximum(1 - down_a, eps)))
            lg_per = np.einsum("tka,a->tk", A, np.log(np.maximum(1 - per_a, eps)))
            lg_ov = np.einsum("tka,ta->tk", A, np.log(np.maximum(1 - ov_t, eps)))
            qdel = np.where(cap_eff > 0, q / np.maximum(cap_eff, 1e-9), 0) * 1000  # ms
            path_qdel = np.einsum("tka,a->tk", A, qdel)
            # ---------------- data plane: VNF pools
            pools.step_ready(now)
            arr_sh = np.einsum("tk,tks->s", lam_s[:, None] * U, Ssite)
            arr_t = np.einsum("tk,tks->ts", lam_s[:, None] * U, Ssite)
            csh, ct = pools.cap_sh(), pools.cap_t()
            qsn = pools.qsh + (arr_sh - csh) * C.DT
            bsh = csh * C.VNF_BUFFER_MS / 1000
            ovs = np.maximum(0, qsn - bsh); pools.qsh = np.clip(qsn, 0, bsh)
            qtn = pools.qt + (arr_t - ct) * C.DT
            bt = ct * C.VNF_BUFFER_MS / 1000
            ovt = np.maximum(0, qtn - bt); pools.qt = np.clip(qtn, 0, bt)
            fsh = np.where(arr_sh > 0, ovs / np.maximum(arr_sh * C.DT, 1e-12), 0)
            ft = np.where(arr_t > 0, ovt / np.maximum(arr_t * C.DT, 1e-12), 0)
            if self.flags["prio"]:
                rem = ovs.copy(); fsh_t = np.zeros((T, nS))
                for i in sorted(range(T), key=lambda i: -C.PRIO_CLASS[C.TENANTS[i]]):
                    vol = arr_t[i] * C.DT
                    d = np.minimum(rem, vol); rem -= d
                    fsh_t[i] = np.where(vol > 0, d / np.maximum(vol, 1e-12), 0)
            else:
                fsh_t = np.repeat(fsh[None], T, 0)
            vfrac = 1 - (1 - fsh_t[np.arange(T)[:, None], site]) * (1 - ft[np.arange(T)[:, None], site])     # (T,K)
            lg_v = np.log(np.maximum(1 - vfrac, eps))
            vdel = (pools.qsh / np.maximum(csh, 1e-9))[site] * 1000 + (pools.qt / np.maximum(ct, 1e-9))[np.arange(T)[:, None], site] * 1000
            pools.record(arr_sh, arr_t)
            if now - last_hpa >= C.HPA_PERIOD:
                last_hpa = now
                pools.hpa(now)
            # ---------------- accounting
            lg_tot = lg_down + lg_per + lg_ov + lg_v
            surv = np.exp(lg_tot)
            flow = lam_s[:, None] * U * C.DT
            off[:, s] = lam_s * C.DT
            dv = (flow * surv)
            deliv[:, s] = dv.sum(1)
            lost_k = flow * (1 - surv)
            denom = np.where(lg_tot < -1e-15, lg_tot, -1e-15)
            for ci, lg in enumerate((lg_down, lg_per, lg_ov, lg_v)):
                cause[ci, :, s] = (lost_k * lg / denom).sum(1)
            pd = net.path_prop + path_qdel + vdel
            wsum = dv.sum(1)
            delay[:, s] = np.where(wsum > 0, (dv * pd).sum(1) / np.maximum(wsum, 1e-15), np.nan)
            sh_new = np.einsum("tk,tks->ts", U, Ssite); sh_old = np.einsum("tk,tks->ts", Uprev, Ssite)
            site_moved[:, s] = np.maximum(0, sh_new - sh_old).sum(1) * lam_s     # Gbps moved to another site
            dU = 0.5 * np.abs(U - Uprev).sum(1)
            churn[s] = (dU * lam_s).sum()
            offprim[s] = ((1 - U[:, 0]) * lam_s).sum() * C.DT
            replicas[s] = pools.total()
            if record_ts:
                ts["U"][s] = U; ts["util"][s] = load / net.cap
                psh, pt = pools.n_pending()
                ts["rep_sh"][s] = pools.ready_sh; ts["rep_t"][s] = pools.ready_t
                ts["risk"][s] = risk_hold if self.base == "RAPP" else (self.risk["p"][max(c_idx, 0)] if self.risk is not None else 0)
                ts["bfd"][s] = bfd_up
        return dict(off=off, deliv=deliv, delay=delay, cause=cause, churn=churn, offprim=offprim, bg_lost=bg_lost, site_moved=site_moved,
                    replicas=replicas, solve_times=np.array(solve_times), n_activations=n_activations,
                    ts=ts)

    # ---------------------------------------------------------------- SR weight actuation
    @staticmethod
    def _quantize(U, Uold, q=C.WEIGHT_STEPS, deadband=None):
        """SR Policy weights are small integers (weighted ECMP buckets [2]): round each tenant's
        split to multiples of 1/q (largest remainder) and skip updates smaller than one bucket."""
        deadband = 1.0 / q if deadband is None else deadband
        out = Uold.copy()
        for i in range(U.shape[0]):
            x = U[i] * q
            fl = np.floor(x + 1e-9)
            rem = int(round(q - fl.sum()))
            if rem > 0:
                fl[np.argsort(-(x - fl))[:rem]] += 1
            ui = fl / q
            if 0.5 * np.abs(ui - Uold[i]).sum() >= deadband - 1e-9 or (U[i][Uold[i] > 0] == 0).any():
                out[i] = ui
        return out

    # ---------------------------------------------------------------- threshold baseline
    def _thr_step(self, U, c_idx, s, bfd_up, cnt, active, link, healthy_since, now):
        """AI-MRCE-style: p > THR_P for 3 consecutive 1 s decisions on a link of the tenant's
        primary path -> move the whole tenant to the best path avoiding that link (one action, no
        capacity check). Revert after the alarmed link has been healthy for 60 s."""
        n_new = 0
        if c_idx % int(C.THR_CADENCE / C.CTRL_PERIOD) == 0:
            p = self.risk["p"][c_idx]
            cnt[:] = np.where(p > C.THR_P, cnt + 1, 0)
        p = self.risk["p"][c_idx]
        for i in range(self.T):
            prim_links = np.where(self.net.A_link[i, 0] > 0)[0]
            if not active[i]:
                alarm = [l for l in prim_links if cnt[l] >= C.THR_PERSIST]
                ok = bfd_up.copy()
                if alarm:
                    ok[alarm] = False
                    k = self._best_path(i, ok)
                    if k != 0:
                        active[i] = True; link[i] = alarm[0]; healthy_since[i] = now; n_new += 1
                        U[i] = 0; U[i, k] = 1
                        continue
                k = self._best_path(i, bfd_up)
                U[i] = 0; U[i, k] = 1
            else:
                l = link[i]
                if p[l] > 0.1 or not bfd_up[l]:
                    healthy_since[i] = now
                if now - healthy_since[i] >= 60.0:
                    active[i] = False
                else:
                    ok = bfd_up.copy(); ok[l] = False
                    k = self._best_path(i, ok)
                    U[i] = 0; U[i, k] = 1
        return U, n_new

    # ---------------------------------------------------------------- predict-then-migrate baseline
    def _mig_step(self, U, now, risk, bfd_up, lam_hat, bg_now, st):
        """Predict-then-migrate, after Zhai et al. (Comput. Netw. 2023): when the predicted failure
        probability of a link on a tenant's current path exceeds THR_P, choose the surviving
        candidate path whose bottleneck has the most spare capacity, order the pods its site
        needs for the whole tenant, wait until they are ready, then move the whole tenant at once.
        Revert to the preferred path after the alarmed link has been healthy for 60 s."""
        net, T = self.net, self.T
        n_new = 0
        cap = net.cap * self.imp.capf[min(int(now / C.DT), self.n_steps - 1)][net.arc_link]
        load = bg_now + np.einsum("tk,tka->a", lam_hat[:, None] * U, net.A)
        S = self._ssite()
        for i in range(T):
            cur = int(np.argmax(U[i]))
            if st["state"][i] == 0:
                links = np.where(net.A_link[i, cur] > 0)[0]
                alarm = [l for l in links if risk[l] > C.THR_P and bfd_up[l]]
                if not alarm:
                    k = self._best_path(i, bfd_up); U[i] = 0; U[i, k] = 1
                    continue
                ok = bfd_up.copy(); ok[alarm] = False
                mask = self._path_links_ok(ok)[i]
                if not mask.any():
                    continue
                own = lam_hat[i] * net.A[i, cur]
                spare = [(cap - (load - own)) [net.A[i, k] > 0].min() if mask[k] else -np.inf for k in range(self.K)]
                k = int(np.argmax(spare))
                Ut = U.copy(); Ut[i] = 0; Ut[i, k] = 1
                need_sh = np.einsum("tk,tks->s", lam_hat[:, None] * Ut, S)
                need_t = np.einsum("tk,tks->ts", lam_hat[:, None] * Ut, S)
                self._apply_floor(now, need_sh, need_t, C.PRESCALE_MARGIN)
                st["state"][i] = 1; st["link"][i] = alarm[0]; st["k"][i] = k; st["since"][i] = now
            elif st["state"][i] == 1:
                k = st["k"][i]; si = net.site_idx[i, k]
                psh, pt = self.pools.n_pending()
                ready = (pt[i, si] == 0 and psh[si] == 0) or now - st["since"][i] > 30.0
                if ready:
                    U[i] = 0; U[i, k] = 1; st["state"][i] = 2; st["since"][i] = now; n_new += 1
            else:
                l = st["link"][i]
                if risk[l] > 0.1 or not bfd_up[l]:
                    st["since"][i] = now
                if now - st["since"][i] >= 60.0:
                    st["state"][i] = 0
                else:
                    k = st["k"][i]
                    if self._path_links_ok(bfd_up)[i, k]:
                        U[i] = 0; U[i, k] = 1
        return U, n_new

    # ---------------------------------------------------------------- optimisers
    def _optimise(self, U, s, c_idx, bfd_up, bg_now, rapp, init=False):
        net = self.net
        T, K = self.T, self.K
        mask = self._path_links_ok(bfd_up)
        capf = self.imp.capf[s]
        cap_now = net.cap * capf[net.arc_link]
        if self.base == "L2":
            # single-step min sum rho^2 (with small regulariser) over current measured state [14]
            lam = self.lam[:, s][:, None]
            P = dict(lam=lam, bg=bg_now, cap=cap_now[:, None], sig_lam=np.zeros_like(lam),
                     sig_bg=np.zeros(net.n_arcs), U0=U.copy(), ell=np.zeros((T, K, 1)),
                     cap_sh=np.full((len(C.SITES), 1), 1e6), cap_t=np.full((T, len(C.SITES), 1), 1e6))
            return self._l2_solve(P, mask)
        # ---------------- RAPP MPC
        N = C.MPC_N
        if init:
            lam = np.repeat(self.lam[:, :1], N, 1)
            sig_lam = 0.05 * lam
            p = np.zeros(net.n_links)
            pools_sh = np.full((len(C.SITES), N), 1e6); pools_t = np.full((T, len(C.SITES), N), 1e6)
        else:
            steps = np.arange(1, N + 1)
            lam = np.maximum(0, rapp["lam_hat"][:, None] + rapp["trend"][:, None] * steps[None, :])
            sig_lam = rapp["sig"][:, None] * np.sqrt(steps)[None, :]
            p = rapp["p"]
            pools_sh, pools_t = self.pools.cap_forecast(rapp["now"], N)
            pools_sh = np.maximum(pools_sh, 1e-3); pools_t = np.maximum(pools_t, 1e-3)
        # failure probability by horizon step (constant hazard over PRED_HORIZON)
        h = 1 - (1 - np.clip(p, 0, 0.999)) ** (C.CTRL_PERIOD / C.PRED_HORIZON)
        F = 1 - (1 - h[:, None]) ** (np.arange(1, N + 1)[None, :])          # (L, N)
        w = int(C.PER_SMOOTH / C.DT)
        per_arc = self.imp.per[max(0, s - w + 1):s + 1].mean(0)[net.arc_link]
        per_arc = np.maximum(0, per_arc - C.PER_DEADZONE)
        p = np.maximum(0, p - C.RISK_DEADZONE) / (1 - C.RISK_DEADZONE)
        per_path = np.einsum("tka,a->tk", net.A, per_arc)
        risk_path = np.einsum("tkl,lj->tkj", net.A_link, F)
        ell = (C.W_PER * per_path[:, :, None] + C.W_RISK * risk_path
               + C.W_LAT * self.mpc.stretch[:, :, None])
        P = dict(lam=lam, bg=bg_now, cap=np.repeat(np.maximum(cap_now, 1e-3)[:, None], N, 1),
                 sig_lam=sig_lam, sig_bg=0.05 * bg_now, U0=U.copy(), ell=ell,
                 cap_sh=pools_sh, cap_t=pools_t)
        if self.flags["n1"]:
            mult = 1.0 if init else self.bg_mult[s]
            P["bg_cont"] = net.bg_cont() * mult
            P["n1_w"] = bfd_up.astype(float)
        Uplan, _ = self.mpc.solve(P, mask)
        self.plan = Uplan
        return Uplan[:, :, 0].copy()

    def _l2_solve(self, P, mask):
        m = self.l2
        T, K = self.T, self.K
        # min sum rho^2 : reuse MPC machinery with knee 0 and no penalties
        knee, cong = C.RHO_KNEE, C.W_CONG
        C.RHO_KNEE, C.W_CONG = 0.0, 1.0
        P["rho_cap"] = np.full_like(P["cap"], 10.0)
        try:
            U, _ = m.solve(P, mask, iters=60)
        finally:
            C.RHO_KNEE, C.W_CONG = knee, cong
        return U[:, :, 0].copy()

    # ---------------------------------------------------------------- K8s pre-scaling
    def _prescale(self, now, U, risk, bfd_up, lam_hat, bg_now):
        """Order replicas before traffic needs them:
        (a) for the loads the MPC plans over its horizon, and
        (b) for the contingency split that would apply if every link with risk > PRESCALE_P failed."""
        net = self.net
        T, K, nS = self.T, self.K, len(C.SITES)
        S = self.mpc.Ssite
        plan = self.plan                                           # (T,K,N)
        lam = lam_hat[:, None]
        need_sh = np.einsum("tkj,tks->sj", lam[:, :, None] * plan, S).max(1)
        need_t = np.einsum("tkj,tks->tsj", lam[:, :, None] * plan, S).max(2)
        risky = risk > C.PRESCALE_P
        if risky.any():
            ok = bfd_up & ~risky
            mask = self._path_links_ok(ok)
            mask = np.where(mask.any(1, keepdims=True), mask, self._path_links_ok(bfd_up))
            # contingency: shift share on risky paths to the best surviving path, proportionally
            Uc = U.copy()
            for i in range(T):
                bad = ~mask[i]
                if Uc[i, bad].sum() > 0 and mask[i].any():
                    mv = Uc[i, bad].sum(); Uc[i, bad] = 0
                    Uc[i, int(np.where(mask[i])[0][0])] += mv
            need_sh = np.maximum(need_sh, np.einsum("tk,tks->s", lam * Uc, S))
            need_t = np.maximum(need_t, np.einsum("tk,tks->ts", lam * Uc, S))
        # pre-scale only where the planned / contingency load would exceed what is (being) provisioned
        f_sh = np.ceil(C.PRESCALE_MARGIN * need_sh / (C.MU_SHARED * C.VNF_RHO_CAP))
        f_t = np.ceil(C.PRESCALE_MARGIN * need_t / (C.MU_TENANT * C.VNF_RHO_CAP))
        cur_sh = self.pools.ready_sh + self.pools.n_pending()[0]
        cur_t = self.pools.ready_t + self.pools.n_pending()[1]
        if (f_sh > cur_sh).any() or (f_t > cur_t).any():
            self.pools.set_floor(now, np.where(f_sh > cur_sh, f_sh, 0), np.where(f_t > cur_t, f_t, 0))

    # ---------------------------------------------------------------- contingency provisioning (v2)
    def _contingency_need(self, U, lam_hat, links, bfd_up):
        """Worst-case per-pool load over the single-link contingencies in `links`, assuming the
        data-plane FRR rule (traffic on dead lists moves to the best surviving list)."""
        S = self.mpc.Ssite if self.mpc is not None else self._ssite()
        lam = lam_hat[:, None]
        need_sh = np.einsum("tk,tks->s", lam * U, S)
        need_t = np.einsum("tk,tks->ts", lam * U, S)
        for c in links:
            ok = bfd_up.copy(); ok[c] = False
            Uc, _ = self._frr(U.copy(), ok)
            need_sh = np.maximum(need_sh, np.einsum("tk,tks->s", lam * Uc, S))
            need_t = np.maximum(need_t, np.einsum("tk,tks->ts", lam * Uc, S))
        return need_sh, need_t

    def _ssite(self):
        if not hasattr(self, "_S"):
            T, K, nS = self.T, self.K, len(C.SITES)
            self._S = np.zeros((T, K, nS))
            for i in range(T):
                for k in range(K):
                    self._S[i, k, self.net.site_idx[i, k]] = 1
        return self._S

    def _apply_floor(self, now, need_sh, need_t, margin):
        f_sh = np.ceil(margin * need_sh / (C.MU_SHARED * C.VNF_RHO_CAP))
        f_t = np.ceil(margin * need_t / (C.MU_TENANT * C.VNF_RHO_CAP))
        cur_sh = self.pools.ready_sh + self.pools.n_pending()[0]
        cur_t = self.pools.ready_t + self.pools.n_pending()[1]
        if (f_sh > cur_sh).any() or (f_t > cur_t).any():
            self.pools.set_floor(now, np.where(f_sh > cur_sh, f_sh, 0), np.where(f_t > cur_t, f_t, 0))
