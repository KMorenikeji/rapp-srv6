"""Emulation of one run: Abilene with Linux kernel SRv6 routers in network namespaces.

Run inside an unprivileged user+network+mount namespace:
    unshare -rnm --propagation private python3 emu/run_emu.py S1_degrade_cut 50003 RAPP out.json

Scale: 1 simulated Gbps = 1 Mbit/s = 100 packets/s of 1250 bytes (links 10 Mbit/s, 25-packet
buffers). Failures replay the simulator's impairment realisation for the same seed on the real
links (netem loss and rate, interface down/up). The controller is the simulator's own RAPP code,
fed with measured telemetry (probe loss, interface rate, BFD state, offered traffic, served
packets); its outputs are SR Policy weights read by the head-end traffic sources and replica
counts realised as replica threads with the simulator's start-up delay distribution."""
import os, sys, json, time, subprocess, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from src import config as C
from src.topology import Network, NODES, LINKS
from src.failures import generate
from src.experiment import target_links, event_window
from src.sim import Simulation, Pools
from src.predictor import Predictor, features_at
import shm

PPS = 100.0                       # packets/s per simulated Gbps
LIM = 25                          # link buffer, packets (25 ms at 10 Mbit/s)
RCV_SH, RCV_T = 12000, 8000        # receive buffer per replica (bytes; about 20 ms of service)
MAXREP = 400


class NS:
    """Persistent shell per namespace for fast command execution."""
    def __init__(self):
        self.sh = {}

    def run(self, ns, cmd, check=False):
        full = ["ip", "netns", "exec", ns, "sh", "-c", cmd] if ns else ["sh", "-c", cmd]
        r = subprocess.run(full, capture_output=True, text=True)
        if check and r.returncode:
            raise RuntimeError(f"[{ns}] {cmd}\n{r.stderr}")
        return r

    def bg(self, ns, cmd):
        if ns not in self.sh:
            self.sh[ns] = subprocess.Popen(["ip", "netns", "exec", ns, "sh"], stdin=subprocess.PIPE, text=True,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sh[ns].stdin.write(cmd + "\n"); self.sh[ns].stdin.flush()


def h(i):
    return f"{i + 1:x}"


def build(net, X):
    N = len(NODES)
    os.makedirs("/run/netns", exist_ok=True)
    sysc = ("sysctl -qw net.ipv6.conf.all.forwarding=1 net.ipv6.conf.all.seg6_enabled=1 "
            "net.ipv6.conf.default.seg6_enabled=1 net.ipv6.conf.all.accept_dad=0 net.ipv6.conf.default.accept_dad=0 "
            "net.core.rmem_max=8388608 net.core.wmem_max=8388608 2>/dev/null; true")
    for i, n in enumerate(NODES):
        X.run(None, f"ip netns add r{i}", True)
        X.run(f"r{i}", f"ip link set lo up; {sysc}; ip -6 addr add fc00:0:{h(i)}::100/128 dev lo", True)
    ifc = {}
    for li, (u, v, d) in enumerate(LINKS):
        a, b = NODES.index(u), NODES.index(v)
        X.run(None, f"ip link add e{li}a netns r{a} type veth peer name e{li}b netns r{b}", True)
        for side, (r, peer) in enumerate(((a, b), (b, a))):
            dev = f"e{li}{'ab'[side]}"
            X.run(f"r{r}", f"ip link set {dev} up; sysctl -qw net.ipv6.conf.{dev}.seg6_enabled=1; "
                           f"ip -6 addr add fd00:0:{h(li)}::{side + 1}/64 dev {dev} nodad; "
                           f"tc qdisc add dev {dev} root netem delay {d}ms rate {10 * 1000}kbit limit {LIM}", True)
            ifc[(r, peer)] = (dev, f"fd00:0:{h(li)}::{2 - side}", li, side)
        # control channel for BFD: same delay and the same physical impairments (loss, cut) as the
        # data link, but no rate limit, as BFD packets are sent in a strict-priority queue
        X.run(None, f"ip link add c{li}a netns r{a} type veth peer name c{li}b netns r{b}", True)
        for side, r in enumerate((a, b)):
            dev = f"c{li}{'ab'[side]}"
            X.run(f"r{r}", f"ip link set {dev} up; ip -6 addr add fd02:0:{h(li)}::{side + 1}/64 dev {dev} nodad; "
                           f"tc qdisc add dev {dev} root netem delay {d}ms limit 1000", True)
    # local SIDs (seg6local routes are bound to a real interface; binding them to lo drops packets)
    # (an always-up internal veth pair per router: a link that goes down must not take its SIDs with it)
    for i in range(N):
        X.run(f"r{i}", f"ip link add sid0 type veth peer name sid1; ip link set sid0 up; ip link set sid1 up; "
                       f"ip -6 route add fc00:0:{h(i)}:1::5/128 encap seg6local action End dev sid0; "
                       f"ip -6 route add fc00:0:{h(i)}:1::6/128 encap seg6local action End.DT6 table 254 dev sid0", True)
    # strict-hop SIDs of neighbours always via the direct link
    for (r, peer), (dev, nh, li, side) in ifc.items():
        X.run(f"r{r}", f"ip -6 route add fc00:0:{h(peer)}:1::/64 via {nh} dev {dev}", True)
    # NF hosts at the edge sites
    for si, sname in enumerate(C.SITES):
        r = NODES.index(sname)
        X.run(None, f"ip netns add n{si}", True)
        X.run(None, f"ip link add s{si}r netns r{r} type veth peer name s{si}n netns n{si}", True)
        X.run(f"r{r}", f"ip link set s{si}r up; ip -6 addr add fd01:0:{h(si)}::1/64 dev s{si}r nodad; "
                       f"ip -6 route add fc01::/16 via fd01:0:{h(si)}::2 dev s{si}r", True)
        X.run(f"n{si}", f"ip link set lo up; {sysc}; ip link set s{si}n up; "
                        f"ip -6 addr add fd01:0:{h(si)}::2/64 dev s{si}n nodad; "
                        f"ip -6 route add local fc01::/16 dev lo; ip -6 route add default via fd01:0:{h(si)}::1", True)
    # tenant segment lists
    for i, t in enumerate(C.TENANTS):
        eg = NODES.index(C.TENANT_EGRESS[t])
        X.run(f"r{eg}", f"ip -6 route add local fc02:{h(i)}::/32 dev lo table main", True)
        for k, p in enumerate(net.paths[t]):
            site = net.path_site[t][k]
            j = p.index(site)
            ing = NODES.index(p[0])
            if j > 0:
                segs = [f"fc00:0:{h(NODES.index(x))}:1::5" for x in p[1:j]] + [f"fc00:0:{h(NODES.index(site))}:1::6"]
                dev = ifc[(ing, NODES.index(p[1]))][0]
                X.run(f"r{ing}", f"ip -6 route add fc01:{h(i)}:{h(k)}::/48 encap seg6 mode encap segs {','.join(segs)} dev {dev}", True)
            rest = p[j + 1:]
            if rest:
                sr = NODES.index(site)
                segs = [f"fc00:0:{h(NODES.index(x))}:1::5" for x in rest[:-1]] + [f"fc00:0:{h(eg)}:1::6"]
                dev = ifc[(sr, NODES.index(rest[0]))][0]
                X.run(f"r{sr}", f"ip -6 route add fc02:{h(i)}:{h(k)}::/48 encap seg6 mode encap segs {','.join(segs)} dev {dev}", True)
    return ifc


def igp_routes(net, ifc, failed):
    import networkx as nx
    G = net.G.copy()
    for li in failed:
        u, v, _ = LINKS[li]
        if G.has_edge(u, v):
            G.remove_edge(u, v)
    out = {}
    sp = dict(nx.all_pairs_dijkstra_path(G, weight="delay"))
    for a, n in enumerate(NODES):
        cmds = []
        for b, m in enumerate(NODES):
            if a == b:
                continue
            if m in sp.get(n, {}):
                nh = NODES.index(sp[n][m][1])
                dev, addr, _, _ = ifc[(a, nh)]
                cmds.append(f"ip -6 route replace fc00:0:{h(b)}::/48 via {addr} dev {dev}")
            else:
                cmds.append(f"ip -6 route del fc00:0:{h(b)}::/48 2>/dev/null")
        out[a] = cmds
    return out


class EmuPools(Pools):
    """Simulator pool logic (HPA, floors, forecasts); replicas realised as NF threads."""
    def __init__(self, net, rng, init_sh, init_t, pod_start, S):
        self.S = S; self.slot_of = {}; self.ready_slots = {}; self.next_slot = 0
        super().__init__(net, rng, init_sh, init_t, pod_start)
        for s in range(self.nS):
            for _ in range(int(self.ready_sh[s])):
                self._spawn(0, s, 0.0, ready_now=True)
            for i in range(self.T):
                for _ in range(int(self.ready_t[i, s])):
                    self._spawn(1, (i, s), 0.0, ready_now=True)

    def _key(self, kind, idx):
        return (0, idx) if kind == 0 else (1, tuple(idx))

    def _spawn(self, kind, idx, delay, ready_now=False):
        slot = self.next_slot; self.next_slot += 1
        site = idx if kind == 0 else idx[1]; t = 0 if kind == 0 else idx[0]
        self.S["SLOT"][slot] = [site, kind, t, 1, int(delay * 1000)]
        if ready_now:
            self.ready_slots.setdefault(self._key(kind, idx), []).append(slot)
        return slot

    def _launch(self, now, kind, idx, n):
        for _ in range(int(n)):
            d = float(self.rng.uniform(*self.pod_start))
            slot = self._spawn(kind, idx, d)
            self.pend.append((now + d, kind, idx))
            self.pend_slots = getattr(self, "pend_slots", []) + [(now + d, kind, idx, slot)]

    def step_ready(self, now):
        keep, keep_s = [], []
        for (rt, kind, idx, slot) in getattr(self, "pend_slots", []):
            if self.S["SLOT"][slot, 3] == 3:
                if kind == 0: self.ready_sh[idx] += 1
                else: self.ready_t[idx] += 1
                self.ready_slots.setdefault(self._key(kind, idx), []).append(slot)
            else:
                keep_s.append((rt, kind, idx, slot)); keep.append((rt, kind, idx))
        self.pend_slots = keep_s; self.pend = keep

    def _reconcile(self, now, use_hpa):
        super()._reconcile(now, use_hpa)
        for (kind, idx), slots in self.ready_slots.items():
            want = int(self.ready_sh[idx]) if kind == 0 else int(self.ready_t[idx])
            while len(slots) > want:
                s = slots.pop(); self.S["SLOT"][s, 3] = 4

    def served(self):
        """Served packets per pool (shared per site, tenant per (t, site))."""
        sv = np.array(self.S["SERVED"]); sh = np.zeros(self.nS); tt = np.zeros((self.T, self.nS))
        for slot in range(self.next_slot):
            site, kind, t = self.S["SLOT"][slot, 0], self.S["SLOT"][slot, 1], self.S["SLOT"][slot, 2]
            if kind == 0: sh[site] += sv[slot]
            else: tt[t, site] += sv[slot]
        return sh, tt


def main(scenario, seed, method, out, t_start=0.0, t_end=None, pred_path=None):
    t_end = t_end or C.T_SIM
    net = Network()
    n_steps = int(C.T_SIM / C.DT)
    imp = generate(scenario, net.n_links, n_steps, np.random.default_rng(seed), target_links(net))
    ref = Simulation(net, imp, method, seed, risk=None, opts={})
    L, T, K, N = net.n_links, len(C.TENANTS), C.K_PATHS, len(NODES)

    class Meas: pass
    meas = Meas(); meas.up = np.ones((n_steps, L), bool); meas.per = np.full((n_steps, L), 1e-6)
    meas.capf = np.ones((n_steps, L))
    ref.imp = meas
    pred = Predictor.load(pred_path or os.path.join(ROOT, "models", "predictor.pkl")) if ref.base == "RAPP" else None
    if pred is not None:
        from fastpred import FastPredictor
        pred = FastPredictor(pred)
    bg_cache = {}; n_bad = [0]

    shutil.rmtree(shm.SHM, ignore_errors=True)
    S = shm.create(T, K, L, N, MAXREP, net.A_link.astype(np.int8) > 0, net.path_valid)
    X = NS()
    ifc = build(net, X)
    for a, cmds in igp_routes(net, ifc, set()).items():
        X.run(f"r{a}", "; ".join(cmds), True)
    procs = []
    py = sys.executable
    W = os.path.join(HERE, "workers.py")
    for a in range(N):
        spec = [f"{2 * li + side},fd02:0:{h(li)}::{side + 1},fd02:0:{h(li)}::{2 - side}"
                for (r, p), (dev, nh, li, side) in ifc.items() if r == a]
        sink = "1" if NODES[a] in C.TENANT_EGRESS.values() else "0"
        procs.append(subprocess.Popen(["ip", "netns", "exec", f"r{a}", py, W, "router", str(a), str(N), sink]))
        procs.append(subprocess.Popen(["ip", "netns", "exec", f"r{a}", py, W, "bfd"] + spec))
    for si in range(len(C.SITES)):
        procs.append(subprocess.Popen(["ip", "netns", "exec", f"n{si}", py, W, "nfm", str(si),
                                       str(C.MU_SHARED * PPS), str(C.MU_TENANT * PPS), str(RCV_SH), str(RCV_T)]))
    for i, t in enumerate(C.TENANTS):
        procs.append(subprocess.Popen(["ip", "netns", "exec", f"r{NODES.index(C.TENANT_INGRESS[t])}", py, W, "gen", str(i)]))
    # controller state, initial routing and pools as in the simulator
    U = np.zeros((T, K)); U[:, 0] = 1.0
    base = ref.base
    if base == "RAPP":
        U = ref._optimise(U, 0, 0, np.ones(L, bool), net.route_background(net.bg_demand, set()), None, init=True)
    Ss = ref._ssite()
    s_first = int(round(t_start / C.DT))
    init_sh = np.einsum("tk,tks->s", ref.lam[:, s_first:s_first + 1] * U, Ss)
    init_t = np.einsum("tk,tks->ts", ref.lam[:, s_first:s_first + 1] * U, Ss)
    pools = EmuPools(net, np.random.default_rng(seed + 777), init_sh, init_t, C.POD_START, S)
    ref.pools = pools
    S["W"][...] = U
    pair_idx = [(NODES.index(a), NODES.index(b)) for a, b in net.bg_pairs]
    bgmat = np.zeros((N, N))
    for (a, b), d in zip(pair_idx, net.bg_demand):
        bgmat[a, b] = d
    time.sleep(2.0)                                   # let replicas bind
    for s in range(pools.next_slot):
        if S["SLOT"][s, 3] != 3:
            time.sleep(0.5)
    # ------------------------------------------------------------- run
    lam_hat = ref.lam[:, s_first].copy(); trend = np.zeros(T); res_var = np.full(T, 0.01)
    risk_hold = np.zeros(L); applied = [(True, 1e-6, 1.0)] * L
    igp_up = np.ones(L, bool); down_since = np.full(L, np.nan); up_since = np.zeros(L); igp_failed = frozenset()
    sent_log = np.zeros((n_steps, T)); recv_log = np.zeros((n_steps, T)); bg_log = np.zeros((n_steps, 2))
    rep_log = np.zeros(n_steps); U_log = np.zeros((n_steps, T, K)); risk_log = np.zeros((n_steps, L))
    ptx_prev = np.array(S["PTX"], float); prx_prev = np.array(S["PRX"], float)
    hist_tx = []; hist_rx = []
    sv_prev = pools.served(); last_hpa = 0.0; c_idx = -1; solve = []
    t0 = time.monotonic(); lag = []
    S["CTRL"][0] = 1
    s_last = int(round(t_end / C.DT))
    last_hpa = t_start
    for s in range(s_first, s_last):
        tgt = t0 + (s - s_first) * C.DT
        dl = tgt - time.monotonic()
        if dl > 0: time.sleep(dl)
        else: lag.append(-dl)
        now = s * C.DT
        # ---- impairments on the real links
        for l in range(L):
            up, per, cf = bool(imp.up[s, l]), float(imp.per[s, l]), float(imp.capf[s, l])
            a0, p0, c0 = applied[l]
            li = l; u, v, d = LINKS[l]; a, b = NODES.index(u), NODES.index(v)
            # a cut drops every packet on the link (the interfaces stay administratively up, so the
            # kernel keeps its addresses and routes, as behind a transport-layer fibre cut)
            if not up:
                per = 1.0
            if up != a0 or abs(per - p0) > max(0.002, 0.15 * p0) or abs(cf - c0) > 0.03:
                for r, dev in ((a, f"c{li}a"), (b, f"c{li}b")):
                    X.bg(f"r{r}", f"tc qdisc change dev {dev} root netem delay {d}ms loss {100 * per:.3f}% limit 1000")
                for r, dev in ((a, f"e{li}a"), (b, f"e{li}b")):
                    X.bg(f"r{r}", f"tc qdisc change dev {dev} root netem delay {d}ms rate {int(10000 * cf)}kbit "
                                  f"loss {100 * per:.3f}% limit {LIM}")
                applied[l] = (up, per, cf)
            else:
                applied[l] = (up, p0, c0)
        # ---- traffic sources
        S["RATE"][...] = ref.lam[:, s] * PPS
        fl = []
        # IGP (background follows OSPF timing, as in the simulator)
        upv = imp.up[s]
        down_since = np.where(~upv & np.isnan(down_since), now, down_since); down_since = np.where(upv, np.nan, down_since)
        up_since = np.where(upv & (up_since < 0), now, up_since); up_since = np.where(~upv, -1.0, up_since)
        igp_down_now = (~upv) & (now - np.nan_to_num(down_since, nan=now) >= C.OSPF_DEAD + C.OSPF_SPF_FIB)
        igp_back = upv & (up_since >= 0) & (now - up_since >= 5.0)
        igp_up = np.where(igp_down_now, False, np.where(igp_back, True, igp_up))
        f = frozenset(np.where(~igp_up)[0].tolist())
        if f != igp_failed:
            igp_failed = f
            for a, cmds in igp_routes(net, ifc, f).items():
                X.bg(f"r{a}", "; ".join(cmds))
        S["BGRATE"][...] = bgmat * ref.bg_mult[s] * PPS
        # ---- telemetry
        ptx = np.array(S["PTX"], float); prx = np.array(S["PRX"], float)
        dtx = ptx - ptx_prev; drx = prx - prx_prev; ptx_prev, prx_prev = ptx, prx
        # probes sent by end e are received by the other end of the same link
        tx_link = dtx.reshape(L, 2).sum(1); rx_link = drx.reshape(L, 2).sum(1)
        hist_tx.append(tx_link); hist_rx.append(rx_link)
        hist_tx = hist_tx[-5:]; hist_rx = hist_rx[-5:]
        tx5, rx5 = np.sum(hist_tx, 0), np.sum(hist_rx, 0)
        meas.per[s] = np.clip(1 - rx5 / np.maximum(tx5, 1), 1e-6, 1.0)
        bfd_up = np.array(S["BFDUP"]).min(0).astype(bool)
        meas.up[s] = bfd_up
        meas.capf[s] = [applied[l][2] for l in range(L)]
        meas.per[s][~bfd_up] = 1.0
        sent_log[s] = np.array(S["SENT"]); recv_log[s] = np.array(S["RECV"])
        bg_log[s] = [np.array(S["BGSENT"]).sum(), np.array(S["BGRECV"]).sum()]
        # ---- pools
        pools.step_ready(now)
        sv = pools.served(); dsh = (sv[0] - sv_prev[0]) / C.DT / PPS; dt_ = (sv[1] - sv_prev[1]) / C.DT / PPS; sv_prev = sv
        pools.record(dsh, dt_)
        if now - last_hpa >= C.HPA_PERIOD:
            last_hpa = now; pools.hpa(now)
        rep_log[s] = pools.total()
        # ---- control
        if s % C.STEPS_PER_CTRL == 0 and s > s_first + C.STEPS_PER_CTRL:
            c_idx += 1
            w = C.STEPS_PER_CTRL
            off_meas = (sent_log[s] - sent_log[s - w]) / (w * C.DT) / PPS
            a_ = 0.3
            lvl = a_ * off_meas + (1 - a_) * (lam_hat + trend)
            trend = 0.1 * (lvl - lam_hat) + 0.9 * trend
            res_var = 0.95 * res_var + 0.05 * (off_meas - lam_hat) ** 2
            lam_hat = lvl
            Uprev = U.copy()
            if base == "FRR":
                for i in range(T):
                    k = ref._best_path(i, bfd_up); U[i] = 0; U[i, k] = 1
            elif base == "RAPP":
                p = np.zeros(L)
                if s >= 20:
                    pp, _ = pred.predict(features_at(meas.per, meas.capf, meas.up, s))
                    p = pp.reshape(L); p[~bfd_up] = 1.0
                risk_hold = np.maximum(p, risk_hold * np.exp(-C.CTRL_PERIOD / C.RISK_HOLD))
                if igp_failed not in bg_cache:
                    bg_cache[igp_failed] = net.route_background(net.bg_demand, set(igp_failed))
                bg_now = bg_cache[igp_failed] * ref.bg_mult[s]
                tt = time.perf_counter()
                Un = ref._optimise(U, s, c_idx, bfd_up, bg_now,
                                   dict(p=risk_hold, sigma=np.zeros(L), lam_hat=lam_hat, trend=trend,
                                        sig=np.sqrt(res_var), now=now))
                solve.append(time.perf_counter() - tt)
                bad = ~np.isfinite(Un).all(1) | (Un.sum(1) < 0.5)
                if bad.any():
                    n_bad[0] += 1
                    if os.environ.get("EMU_DEBUG") and n_bad[0] <= 3:
                        csh, ct = pools.cap_forecast(now, C.MPC_N)
                        print("BAD", round(now, 1), Un.round(3).tolist(), "lam", lam_hat.round(2).tolist(),
                              "trend", trend.round(2).tolist(), "sig", np.sqrt(res_var).round(2).tolist(),
                              "capsh_min", float(np.min(csh)), "capt_min", float(np.min(ct)),
                              "nan_per", bool(np.isnan(meas.per[s]).any()), "p", risk_hold.round(2).tolist(), flush=True)
                    Un[bad] = Uprev[bad]
                U = ref._quantize(Un, Uprev)
                ref._prescale(now, U, risk_hold, bfd_up, lam_hat, bg_now)
            S["W"][...] = U
        U_log[s] = U; risk_log[s] = risk_hold
    if os.environ.get("EMU_DEBUG"):
        for r in range(N):
            o = X.run(f"r{r}", "nstat -az 2>/dev/null | grep -E 'Ip6(InNoRoutes|OutNoRoutes|InDiscards)|Udp6(NoPorts|RcvbufErrors)' | awk '$2>0'").stdout
            print("r", r, NODES[r], o.replace("\n", " | "))
        for si in range(len(C.SITES)):
            o = X.run(f"n{si}", "nstat -az 2>/dev/null | grep -E 'Udp6(NoPorts|InDatagrams|RcvbufErrors|OutDatagrams)' | awk '$2>0'").stdout
            print("n", si, o.replace("\n", " | "))
    S["CTRL"][0] = 2
    time.sleep(1.0)
    for pr in procs:
        pr.terminate()
    for pr in procs:
        try: pr.wait(2)
        except Exception: pr.kill()
    # ------------------------------------------------------------- metrics
    a, b = event_window(imp, scenario)
    lag_steps = 4
    b = min(b, t_end - (lag_steps + 1) * C.DT)
    wa, wb = int(a / C.DT), int(b / C.DT)                                     # 200 ms: in-flight packets at the window edges
    off = sent_log[wb] - sent_log[wa]
    dv = recv_log[min(wb + lag_steps, len(recv_log) - 1)] - recv_log[wa + lag_steps]
    res = dict(scenario=scenario, seed=seed, method=method, win=[a, b],
               offered=off.tolist(), delivered=dv.tolist(),
               loss_window=float(1 - dv.sum() / max(off.sum(), 1)),
               loss_window_t=[float(1 - dv[i] / max(off[i], 1)) for i in range(T)],
               bg_loss=float(1 - (bg_log[wb, 1] - bg_log[wa, 1]) / max(bg_log[wb, 0] - bg_log[wa, 0], 1)),
               replica_mean=float(rep_log[s_first:s_last].mean()),
               solve_ms=float(np.mean(solve) * 1000) if solve else None,
               late_steps=len(lag), bad_solves=n_bad[0], max_lag_ms=float(max(lag) * 1000) if lag else 0.0)
    json.dump(res, open(out, "w"))
    np.savez_compressed(out.replace(".json", ".npz"), sent=sent_log, recv=recv_log, U=U_log, risk=risk_log,
                        per=meas.per, up=meas.up, rep=rep_log)
    print(json.dumps(res))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), a[2], a[3], float(a[4]), float(a[5]))
