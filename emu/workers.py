"""Data-plane worker processes for the RAPP emulation (each runs inside one network namespace).

  gen    : tenant traffic source at an ingress head-end. Picks a segment list per packet from the
           SR Policy weights and applies local repair on every packet (traffic on lists through a
           BFD-down link moves to the best surviving list), as TI-LFA does at the repair point.
  router : per-router agent: the tenant receiver (egress routers), the background sink, and the
           router's background source.
  bfd    : per-router BFD-like probing of every attached link on its control channel (15 ms
           interval, 3 missed = down, 5 s hold-down; the probe loss is also the packet-error telemetry).
  nfm    : network-function host of one edge site. Each replica is a thread with its own socket in
           a SO_REUSEPORT group (the kernel spreads packets over replicas by 4-tuple hash), a fixed
           service rate and a small receive buffer; a new replica serves only after its start-up
           delay. Shared FW+DPI replicas listen on port 5000 and pass packets to the tenant's
           NAT+LB replicas on port 6000+t, which send them on towards the egress.
Shared state: numpy memmaps (emu/shm.py)."""
import os, sys, time, socket, struct, random, select, threading
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shm

PKT = 1250                      # bytes per packet; 1 simulated Gbps = 1 Mbit/s = 100 pkt/s
PKT_T = int(os.environ.get("EMU_PKT_T", "1160"))   # tenant inner packet size (bytes)
HDR = struct.Struct("!BBBxIQ")  # tenant, list, kind, seq, t_send_ns
now = time.monotonic


def sock6(reuse=False, rcvbuf=None, bind=None, nonblock=False):
    s = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    if reuse:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    if rcvbuf:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    if bind:
        s.bind(bind)
    if nonblock:
        s.setblocking(False)
    return s


def taddr(prefix, t, k):
    return f"{prefix}:{t + 1:x}:{k + 1:x}::1"


def wait_start(S):
    while S["CTRL"][0] == 0:
        time.sleep(0.01)


# ------------------------------------------------------------------------------------- gen
def run_gen(t):
    S = shm.open_all()
    T, K = S["W"].shape
    inc = np.array(S["LINC"][t], bool)            # (K, L)
    valid = np.array(S["VALID"][t], bool)
    socks = [sock6() for _ in range(64)]          # many source ports so replicas share the load
    # inner packet 1160 bytes: with the outer IPv6 header and an SRH of 1 to 5 segments the
    # packet on the wire is 1224 to 1288 bytes, close to the 1250 bytes the link rates assume
    pad = b"\0" * (PKT_T - 48 - HDR.size)
    dst = [taddr("fc01", t, k) for k in range(K)]
    seq, credit, last = 0, 0.0, now()
    wait_start(S)
    while S["CTRL"][0] == 1:
        t0 = now(); credit += S["RATE"][t] * (t0 - last); last = t0
        n = int(credit); credit -= n
        if n:
            w = np.array(S["W"][t], float)
            up = np.array(S["BFDUP"]).min(0).astype(bool)
            ok = valid & ~(inc[:, ~up].any(1))
            if (w[~ok] > 0).any() and ok.any():
                mv = w[~ok].sum(); w[~ok] = 0; w[int(np.where(ok)[0][0])] += mv
            if w.sum() <= 0:
                w = ok.astype(float) if ok.any() else valid.astype(float)
            cdf = np.cumsum(w / w.sum())
            for _ in range(n):
                k = min(int(np.searchsorted(cdf, random.random())), K - 1)
                seq += 1
                try:
                    random.choice(socks).sendto(HDR.pack(t, k, 0, seq & 0xffffffff, time.monotonic_ns()) + pad,
                                                (dst[k], 5000))
                except OSError:
                    pass
            S["SENT"][t] += n
        time.sleep(0.003)


# ------------------------------------------------------------------------------------- router agent
def run_router(node, n_nodes, is_sink):
    """Background source, background sink and (at egress routers) the tenant receiver."""
    S = shm.open_all()
    sink = sock6(rcvbuf=1 << 22, bind=("::", 7000), nonblock=True) if is_sink else None
    bgs = sock6(rcvbuf=1 << 22, bind=("::", 7001), nonblock=True)
    bgtx = sock6()
    pad = b"\0" * (PKT - 48)
    bgdst = [f"fc00:0:{m + 1:x}::100" for m in range(n_nodes)]
    rd = [bgs] + ([sink] if sink else [])
    credit = np.zeros(n_nodes); last = now()
    while S["CTRL"][0] != 2:
        tt = now()
        if S["CTRL"][0] == 1:
            credit += S["BGRATE"][node] * (tt - last)
            n = np.floor(credit); credit -= n
            for m in np.where(n > 0)[0]:
                for _ in range(int(n[m])):
                    try:
                        bgtx.sendto(pad, (bgdst[m], 7001))
                    except OSError:
                        pass
                S["BGSENT"][node] += int(n[m])
        last = tt
        r, _, _ = select.select(rd, [], [], 0.004)
        for so in r:
            while True:
                try:
                    d = so.recv(2048)
                except (BlockingIOError, OSError):
                    break
                if so is sink:
                    S["RECV"][d[0]] += 1
                else:
                    S["BGRECV"][node] += 1


def run_bfd(spec):
    """BFD-like probing on the control channel of every attached link: 15 ms interval, down after
    3 missed probes, up again after a 5 s hold-down with probes arriving. spec: (end, mine, peer)."""
    S = shm.open_all()
    bfd = [(e, sock6(bind=(mine, 3784), nonblock=True), peer) for e, mine, peer in spec]
    interval, mult, hold = 0.015, 3, 5.0
    last_rx = {e: now() for e, _, _ in bfd}
    down_at = {e: -1e9 for e, _, _ in bfd}
    rd = [s for _, s, _ in bfd]
    nxt = now(); started = False
    while S["CTRL"][0] != 2:
        tt = now()
        if not started and S["CTRL"][0] == 1:
            # sessions come up during set-up; detection starts with the run
            started = True
            for e, _, _ in bfd:
                last_rx[e] = tt; S["BFDUP"][e % 2, e // 2] = 1
        if tt >= nxt:
            for e, so, peer in bfd:
                try:
                    so.sendto(b"b", (peer, 3784))
                except OSError:
                    pass
                S["PTX"][e] += 1
            nxt += interval
            if nxt < tt:
                nxt = tt + interval
        r, _, _ = select.select(rd, [], [], max(0.0, nxt - now()))
        for e, so, _ in bfd:
            if so in r:
                while True:
                    try:
                        so.recv(64)
                    except (BlockingIOError, OSError):
                        break
                    S["PRX"][e] += 1; last_rx[e] = now()
        tt = now()
        if not started:
            continue
        for e, _, _ in bfd:
            side, link = e % 2, e // 2
            if S["BFDUP"][side, link] and tt - last_rx[e] > mult * interval:
                S["BFDUP"][side, link] = 0; down_at[e] = tt
            elif not S["BFDUP"][side, link] and tt - down_at[e] >= hold and tt - last_rx[e] < 2 * interval:
                S["BFDUP"][side, link] = 1


# ------------------------------------------------------------------------------------- NF host
def run_nfm(site, mu_sh, mu_t, rcv_sh, rcv_t):
    """All replicas of one site in a single event loop.
    SLOT rows: (site, kind, tenant, state, delay_ms); state 1 requested, 2 starting, 3 ready, 4 kill.
    A pool (shared FW+DPI, or tenant t's NAT+LB) is served from one socket, as behind a
    load-balancing Service, at n_ready x the per-replica rate (token bucket); its receive buffer
    grows with the number of replicas and overflows when the pool is overloaded. A replica adds
    capacity only after its start-up delay."""
    S = shm.open_all()
    outs = [sock6() for _ in range(32)]
    starting = {}                 # slot -> ready time
    ready = {}                    # slot -> (kind, t)
    pools = {}                    # (kind, t) -> [sock, tokens, n_ready, rcvbuf_set]
    last = now()
    while S["CTRL"][0] != 2:
        tt = now(); dt = tt - last; last = tt
        for slot in np.where((S["SLOT"][:, 0] == site) & (S["SLOT"][:, 3] == 1))[0]:
            S["SLOT"][slot, 3] = 2
            starting[int(slot)] = tt + S["SLOT"][slot, 4] / 1000.0
        for slot, t_ready in list(starting.items()):
            if S["SLOT"][slot, 3] == 4:
                S["SLOT"][slot, 3] = 0; del starting[slot]; continue
            if tt >= t_ready:
                ready[slot] = (int(S["SLOT"][slot, 1]), int(S["SLOT"][slot, 2]))
                S["SLOT"][slot, 3] = 3; del starting[slot]
        for slot in list(ready):
            if S["SLOT"][slot, 3] != 3:
                del ready[slot]; S["SLOT"][slot, 3] = 0
        cnt = {}
        first = {}
        for slot, key in ready.items():
            cnt[key] = cnt.get(key, 0) + 1; first.setdefault(key, slot)
        for key in set(cnt) | set(pools):
            n = cnt.get(key, 0)
            if key not in pools and n > 0:
                kind, t = key
                port = 5000 if kind == 0 else 6000 + t
                pools[key] = [sock6(bind=("::", port), nonblock=True), 1.0, n, 0]
            if key in pools:
                p = pools[key]
                if n == 0:
                    p[0].close(); del pools[key]; continue
                p[2] = n
                want = (rcv_sh if key[0] == 0 else rcv_t) * n
                if p[3] != want:
                    p[0].setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, want); p[3] = want
                mu = mu_sh if key[0] == 0 else mu_t
                p[1] = min(max(2.0, n), p[1] + n * mu * dt)
        rd = [p[0] for p in pools.values() if p[1] >= 1.0]
        if not rd:
            time.sleep(0.002); continue
        r, _, _ = select.select(rd, [], [], 0.002)
        for key, p in pools.items():
            if p[0] not in r:
                continue
            while p[1] >= 1.0:
                try:
                    data = p[0].recv(2048)
                except (BlockingIOError, OSError):
                    break
                p[1] -= 1.0
                try:
                    if key[0] == 0:
                        random.choice(outs).sendto(data, ("::1", 6000 + data[0]))
                    else:
                        random.choice(outs).sendto(data, (taddr("fc02", data[0], data[1]), 7000))
                except OSError:
                    pass
                S["SERVED"][first[key]] += 1


if __name__ == "__main__":
    role, a = sys.argv[1], sys.argv[2:]
    if role == "gen":
        run_gen(int(a[0]))
    elif role == "router":
        run_router(int(a[0]), int(a[1]), a[2] == "1")
    elif role == "bfd":
        run_bfd([(int(e), m, p) for e, m, p in (x.split(",") for x in a)])
    elif role == "nfm":
        run_nfm(int(a[0]), float(a[1]), float(a[2]), int(a[3]), int(a[4]))
