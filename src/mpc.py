"""
Risk-aware MPC over SRv6 policy weights (Layer 2).

Decision variables: U[i, k, j] = share of tenant i's traffic sent on candidate
segment list k at horizon step j (j = 0..N-1, step = CTRL_PERIOD).
Only U[:, :, 0] is applied (receding horizon); the rest warm-starts the next solve.

Cost (summed over the horizon):
  congestion     W_CONG * sum_a max(0, rho_a - RHO_KNEE)^2            (soft-knee, keeps primary path in normal times)
  capacity       W_PEN  * sum_a max(0, rho_a - (RHO_CAP - z*sigma_a/c_a))^2   (chance-tightened cap, [1],[77])
  VNF capacity   W_PEN  * sum_pools max(0, load/(VNF_RHO_CAP*cap_ready(j)) - 1)^2  (pods ready only after start-up)
  expected loss  sum_i w_i lam_i sum_k U * (W_PER*PER_k + W_RISK*F_k(j) + W_LAT*stretch_k)
  smoothness     W_DU * sum_i w_i lam_i ||U_j - U_{j-1}||^2         (anti-flapping, [2],[17],[29])
Constraints: U[i, :, j] in the simplex over allowed paths (paths through a BFD-down link are masked).
Solver: accelerated projected gradient with backtracking and warm start (cf. PGD in [14]).
"""
import numpy as np
from . import config as C


def project_simplex_masked(V, mask):
    """Project each row V[r, :] onto {x >= 0, sum x = 1, x[~mask] = 0}. V: (R, K), mask: (R, K)."""
    R, K = V.shape
    out = np.zeros_like(V)
    big = -1e9
    W = np.where(mask, V, big)
    srt = -np.sort(-W, axis=1)
    css = np.cumsum(srt, axis=1) - 1.0
    ind = np.arange(1, K + 1)
    cond = (srt - css / ind > 0) & (srt > big / 2)
    rho = cond.sum(1)
    rho = np.maximum(rho, 1)
    theta = css[np.arange(R), rho - 1] / rho
    out = np.maximum(np.where(mask, V, 0) - theta[:, None], 0) * mask
    # rows with no allowed path: keep zeros (traffic is lost anyway)
    s = out.sum(1, keepdims=True)
    ok = s[:, 0] > 0
    out[ok] /= s[ok]
    return out


class MPC:
    def __init__(self, net, use_tight=True, use_du=True, horizon=C.MPC_N, use_n1=False):
        self.net = net
        self.use_n1 = use_n1
        if use_n1:
            # contingency c = loss of physical link c. Mc[c,t,k] = path k survives; Bc = fallback path
            L = net.n_links
            Mc = (net.A_link.transpose(2, 0, 1) == 0) & net.path_valid[None]
            Bc = np.zeros(Mc.shape)
            for c in range(L):
                for i in range(Mc.shape[1]):
                    if Mc[c, i].any():
                        Bc[c, i, int(np.where(Mc[c, i])[0][0])] = 1.0
            self.Mc, self.Bc = Mc.astype(float), Bc
            self.has_alt = Mc.any(2).astype(float)            # (L,T)
        self.N = horizon
        self.use_tight = use_tight
        self.use_du = use_du
        w = np.array([C.TENANT_WEIGHT[t] for t in C.TENANTS])
        self.w = w / w.mean()
        self.A = net.A                       # (T, K, arcs)
        self.stretch = net.path_prop / net.path_prop[:, :1] - 1.0
        self.site_idx = net.site_idx         # (T, K)
        self.nS = len(C.SITES)
        T, K, _ = self.A.shape
        # site incidence for shared pools (T, K, S) and tenant pools (T, K, S)
        self.Ssite = np.zeros((T, K, self.nS))
        for i in range(T):
            for k in range(K):
                self.Ssite[i, k, self.site_idx[i, k]] = 1.0
        self.U = None

    # ---------------------------------------------------------------- cost & gradient
    def _cost_grad(self, U, P):
        lam, bg, cap = P["lam"], P["bg"], P["cap"]        # lam (T,N), bg (arcs,), cap (arcs,N)
        A = self.A
        # link loads (arcs, N)
        load = bg[:, None] + np.einsum("tkj,tka->aj", lam[:, None, :] * U, A)
        rho = load / cap
        ex1 = np.maximum(0, rho - C.RHO_KNEE)
        ex2 = np.maximum(0, rho - P["rho_cap"])
        cost = C.W_CONG * (ex1 ** 2).sum() + C.W_PEN * (ex2 ** 2).sum()
        dL = (2 * C.W_CONG * ex1 + 2 * C.W_PEN * ex2) / cap        # d cost / d load  (arcs, N)
        g = lam[:, None, :] * np.einsum("tka,aj->tkj", A, dL)
        # VNF pools: shared (S,N) and tenant (T,S,N)
        ls = np.einsum("tkj,tks->sj", lam[:, None, :] * U, self.Ssite)
        xs = np.maximum(0, ls / (C.VNF_RHO_CAP * P["cap_sh"]) - 1)
        lt = np.einsum("tkj,tks->tsj", lam[:, None, :] * U, self.Ssite)
        xt = np.maximum(0, lt / (C.VNF_RHO_CAP * P["cap_t"]) - 1)
        cost += C.W_PEN * ((xs ** 2).sum() + (xt ** 2).sum())
        gs = 2 * C.W_PEN * xs / (C.VNF_RHO_CAP * P["cap_sh"])      # (S,N)
        gt = 2 * C.W_PEN * xt / (C.VNF_RHO_CAP * P["cap_t"])       # (T,S,N)
        g += lam[:, None, :] * (np.einsum("tks,sj->tkj", self.Ssite, gs)
                                + np.einsum("tks,tsj->tkj", self.Ssite, gt))
        # expected-loss / preference term
        wl = self.w[:, None] * lam                                   # (T,N)
        ell = P["ell"]                                               # (T,K,N)
        cost += (wl[:, None, :] * U * ell).sum()
        g += wl[:, None, :] * ell
        # N-1 contingency term: after link c fails, the head-end redistributes each tenant's
        # traffic over its surviving segment lists in proportion to their weights (fallback: best
        # surviving list); background is IGP-rerouted. Penalise post-contingency utilisation > RHO_N1.
        if self.use_n1:
            Mc, Bc, eps = self.Mc, self.Bc, C.N1_EPS
            wc = P["n1_w"]                                               # (L,) contingency weights
            sc = np.einsum("tkj,ctk->ctj", U, Mc) + eps                  # (L,T,N)
            Up = (U[None] * Mc[..., None] + eps * Bc[..., None]) / sc[:, :, None, :]
            Up = Up * self.has_alt[:, :, None, None]
            lc = P["bg_cont"][:, :, None] + np.einsum("ctkj,tka->caj", lam[None, :, None, :] * Up, A)
            rc = lc / P["cap"][None]
            exc = np.maximum(0, rc - C.RHO_N1)
            cost += C.W_N1 * (wc[:, None, None] * exc ** 2).sum()
            dLc = 2 * C.W_N1 * wc[:, None, None] * exc / P["cap"][None]  # (L,arcs,N)
            Gp = lam[None, :, None, :] * np.einsum("tka,caj->ctkj", A, dLc)
            inner = (Gp * Up).sum(2, keepdims=True)
            g += (Mc[..., None] / sc[:, :, None, :] * (Gp - inner) * self.has_alt[:, :, None, None]).sum(0)
        # smoothness
        if self.use_du:
            Uprev = np.concatenate([P["U0"][:, :, None], U[:, :, :-1]], axis=2)
            D = U - Uprev
            cost += C.W_DU * (wl[:, None, :] * D ** 2).sum()
            gD = 2 * C.W_DU * wl[:, None, :] * D
            g += gD
            g[:, :, :-1] -= gD[:, :, 1:]
        return cost, g

    def _proj(self, U, mask):
        T, K, N = U.shape
        V = U.transpose(0, 2, 1).reshape(T * N, K)
        M = np.repeat(mask[:, None, :], N, axis=1).reshape(T * N, K)
        return project_simplex_masked(V, M).reshape(T, N, K).transpose(0, 2, 1)

    def solve(self, P, mask, iters=40):
        T, K, _ = self.A.shape
        N = P["lam"].shape[1]
        if self.U is None or self.U.shape[2] != N:
            U = np.repeat(P["U0"][:, :, None], N, axis=2)
        else:
            U = np.concatenate([self.U[:, :, 1:], self.U[:, :, -1:]], axis=2)
        U = self._proj(U, mask)
        # chance-constraint tightening computed at the warm-start point
        if self.use_tight:
            sig_load = np.sqrt(np.einsum("tkj,tka->taj", P["sig_lam"][:, None, :] * U, self.A).__pow__(2).sum(0) + P["sig_bg"][:, None] ** 2)
            P["rho_cap"] = C.RHO_CAP - C.Z_ALPHA * sig_load / P["cap"]
        else:
            P["rho_cap"] = np.full_like(P["cap"], 0.98)
        step = 0.05
        Y, Uold, tk = U.copy(), U.copy(), 1.0
        f_best, U_best = None, U
        for it in range(iters):
            f, g = self._cost_grad(Y, P)
            while True:
                Un = self._proj(Y - step * g, mask)
                fn, _ = self._cost_grad(Un, P)
                d = Un - Y
                if fn <= f + (g * d).sum() + (d ** 2).sum() / (2 * step) + 1e-12:
                    break
                step *= 0.5
                if step < 1e-8:
                    break
            tn = (1 + np.sqrt(1 + 4 * tk ** 2)) / 2
            Y = Un + ((tk - 1) / tn) * (Un - Uold)
            Y = self._proj(Y, mask)
            Uold, tk = Un, tn
            if f_best is None or fn < f_best:
                f_best, U_best = fn, Un
            step *= 1.2
            if np.abs(d).max() < 2e-3:   # weights are quantised to 1/16, finer precision is wasted
                break
        self.U = U_best
        return U_best, f_best
