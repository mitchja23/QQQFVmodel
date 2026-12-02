r"""Kalman filter for the model: turns one fitted day into a state space, then filters the 10 ms prices to get QQQ's fair value and forecasts.
The model and its fit are in model/combined_model.py (and combined_model_qown.py for QQQ's own news).

State space, one 10 ms step, series a = 0 (QQQ), 1..15 (named), 16 (REST); prices are log mids in bp.
  news       z_t ~ N(0, Qz), Qz = L L' + O;  L = [w'B; B];  O = own news: stocks diag(s2), QQQ's own = w . (stocks' own), so O_QQ = sum w^2 s2, O_Qi = w_i s2_i
  delay      u_a,m,t = rho_a,m u_a,m,t-1 + z_a,t                         one state per exponential m >= 1 with c_a,m > 0
  price      P_a,t = P_a,t-1 + sum_m c_a,m (1 - rho_a,m) rho_a,m u_a,m,t-1 + (sum_m c_a,m (1 - rho_a,m)) z_a,t       (m = 0 is the jump, rho = EPS)
             so Delta P_a,t = sum_s g_a(s) z_a,t-s with g_a(s) = sum_m c_m (1 - rho_m) rho_m^s, the model's delay distribution
  noise      eta_a,k,t = rho_k eta_a,k,t-1 + sqrt(na_a,k (1 - rho_k^2)) xi    (AR(1) on the level, stationary variance na_a,k; one state per amplitude > 0)
  observed   y_a,t = P_a,t + sum_k eta_a,k,t + eps_a,t,  Var eps_a = max(na_a,0, RFLOOR)  (white level noise)
Fair value of series a: FV_a,t = P_a,t + sum_m c_a,m rho_a,m u_a,m,t (all news that has arrived, fully incorporated; the noise gone).
Forecast of y_Q,t+h - y_Q,t: C_Q A^h s_t|t - y_Q,t. The model is time-invariant, so the steady-state gain (DARE, structure-preserving doubling) is used;
steps where a series is not trading get an exact time-varying update until the covariance is back at its steady state."""
import os, sys
import numpy as np, numba as nb, jax.numpy as jnp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import combined_model as W

RFLOOR = 1e-9            # bp^2: floor on the white level-noise variance (a fitted amplitude may be exactly 0); about 3e-5 bp in sd, far below a tick
JUMP = 1e-6              # a component with rho below this is the jump (no state)
NULLTOL = 1e-9           # news-covariance eigenvalues below this (relative) are set to 0: QQQ's news is exactly w . stocks' news, and an own-news variance can be 0


class SS:
    """Linear-Gaussian state space of one fitted day. u: shapes, rn: noise speeds, th: stage-2 parameters, w: weights (N,)."""
    def __init__(self, u, rn, th, w, K=2, own="g", noise=99, kind="four", s2q=0.0):
        """s2q: variance of QQQ's own news per step (model/combined_model_qown.py). 0 gives combined_model.Model unchanged."""
        assert own == "g", "only own news delayed like common news is implemented (all WP8 rungs use it)"
        M = W.Model(u, rn, w, K, own, noise, kind); self.M, self.th = M, np.asarray(th, float)
        B, s2, na = (np.asarray(z, float) for z in M.split(jnp.asarray(th))); c, r = np.asarray(M.c, float), np.asarray(M.r, float)
        n, N = M.n, M.N; w = np.asarray(w, float); self.n, self.B, self.s2, self.na, self.s2q = n, B, s2, na.copy(), float(s2q)
        L = np.vstack([w @ B, B]); O = np.zeros((n, n)); O[1:, 1:] = np.diag(s2); O[0, 0] = (w ** 2 * s2).sum() + self.s2q; O[0, 1:] = O[1:, 0] = w * s2; Qz = L @ L.T + O
        lam, V = np.linalg.eigh(.5 * (Qz + Qz.T)); keep = lam > NULLTOL * lam.max(); self.Qz = (V[:, keep] * lam[keep]) @ V[:, keep].T; self.N = V[:, ~keep]     # news never moves N' FV: day constants
        nq = min(M.q, noise); self.na[:, nq:] = 0.0                                                    # amplitudes the variant switches off
        rho_n = np.column_stack([np.zeros(n), np.asarray(M.rn, float)])                                  # col 0 = white
        idx, Arows = [], []; st = 0; self.blocks = []
        for a in range(n):
            rh, cc = [], []
            for m in range(c.shape[1]):
                if r[a, m] > JUMP and c[a, m] > 0:
                    j = next((i for i, x in enumerate(rh) if abs(x - r[a, m]) < 1e-12), None)
                    if j is None: rh.append(r[a, m]); cc.append(c[a, m])
                    else: cc[j] += c[a, m]                                            # two exponentials at the same speed (e.g. both at the cap) are one state
            ks = [k for k in range(1, nq) if self.na[a, k] > 0]; c0 = (c[a] * (1 - r[a])).sum() - sum(x * (1 - y) for x, y in zip(cc, rh))
            self.blocks.append(dict(P=st, u=list(range(st + 1, st + 1 + len(rh))), e=list(range(st + 1 + len(rh), st + 1 + len(rh) + len(ks))), rho=rh, cc=cc, c0=c0, ks=ks)); st += 1 + len(rh) + len(ks)
        ns = st; self.ns = ns; A = np.zeros((ns, ns)); G = np.zeros((ns, n)); Qe = np.zeros(ns); C = np.zeros((n, ns)); FV = np.zeros((n, ns))
        for a, b in enumerate(self.blocks):
            p = b["P"]; A[p, p] = 1.0; G[p, a] = (c[a] * (1 - r[a])).sum(); C[a, p] = 1.0; FV[a, p] = 1.0
            for j, rm, cm in zip(b["u"], b["rho"], b["cc"]): A[j, j] = rm; G[j, a] = 1.0; A[p, j] = cm * (1 - rm) * rm; FV[a, j] = cm * rm
            for j, k in zip(b["e"], b["ks"]): rk = rho_n[a, k]; A[j, j] = rk; Qe[j] = self.na[a, k] * (1 - rk ** 2); C[a, j] = 1.0
        self.A, self.G, self.C, self.FV = A, G, C, FV; self.Q = G @ self.Qz @ G.T + np.diag(Qe); self.R = np.diag(np.maximum(self.na[:, 0], RFLOOR)); self.c, self.r = c, r
        self.Pp = dare(A, C, self.Q, self.R); S = C @ self.Pp @ C.T + self.R; self.K = np.linalg.solve(S, C @ self.Pp).T                    # filtered = predicted + K (y - C predicted)
        self.Pf = self.Pp - self.K @ C @ self.Pp; self.Pf = .5 * (self.Pf + self.Pf.T)
        D = np.zeros((ns, self.N.shape[1]))
        for a, b in enumerate(self.blocks): D[b["P"]] = self.N[a]
        self.D = D                                                            # state shifts along D are never reached by noise: estimated by GLS (augmented filter)

    # -------------------------------------------------------------- forecasts
    def rows(self, H, a=0):
        """Row vectors r_h = C_a A^h for each h in H (steps); forecast of y_a,t+h - y_a,t = r_h s_t|t - y_a,t."""
        out = {}; v = self.C[a].copy(); h0 = 0
        for h in sorted(H):
            for _ in range(h - h0): v = v @ self.A
            out[h] = v.copy(); h0 = h
        return out

    def fvar(self, H, a=0):
        """Forecast-error variance of y_a,t+h - y_a,t at each h (steady state), and the fair value's variance."""
        out = {}; Hs = sorted(H); v = self.C[a].copy(); acc = 0.0; h0 = 0; e = self.C[a].copy()     # e_j = C_a A^j for the future shocks
        for h in Hs:
            for j in range(h0, h): acc += e @ self.Q @ e; e = e @ self.A
            out[h] = float(e @ self.Pf @ e + acc + self.R[a, a]); h0 = h
        return out, float(self.FV[a] @ self.Pf @ self.FV[a])

    def ret_cov(self, L, S=40000):
        """Return autocovariances C[a, b, l], l = 0..L, implied by the state space (impulse responses); for checking against combined_model.full."""
        n = self.n; psi = np.zeros((n, S + L + 1))                       # Delta P_a,t response to a unit z_a,0
        for a, b in enumerate(self.blocks):
            cm, rm = np.array(b["cc"]), np.array(b["rho"]); s = np.arange(S + L + 1)
            psi[a] = b["c0"] * (s == 0) + ((cm * (1 - rm))[:, None] * rm[:, None] ** s[None]).sum(0)
        out = np.empty((n, n, L + 1))
        for l in range(L + 1): out[:, :, l] = self.Qz * (psi[:, None, :S] * psi[None, :, l:S + l]).sum(2)
        rho_n = np.column_stack([np.zeros(n), np.asarray(self.M.rn, float)]); ll = np.arange(L + 1)
        for a, b in enumerate(self.blocks):
            out[a, a] += self.R[a, a] * np.where(ll == 0, 2.0, np.where(ll == 1, -1.0, 0.0)) - (self.R[a, a] - self.na[a, 0]) * 0       # white (with the floor)
            for k in b["ks"]:
                rk = rho_n[a, k]; out[a, a] += self.na[a, k] * np.where(ll == 0, 2 * (1 - rk), -(1 - rk) ** 2 * rk ** np.maximum(ll - 1, 0))
        return out

    # -------------------------------------------------------------- simulation (Gate A)
    def simulate(self, T, seed):
        """Simulate T steps of observed prices from the state space (to test the filter where the truth is known)."""
        rng = np.random.default_rng(seed); lam, V = np.linalg.eigh(self.Qz); Lz = V * np.sqrt(np.maximum(lam, 0)); qe = np.sqrt(np.maximum(np.diag(self.Q) - np.diag(self.G @ self.Qz @ self.G.T), 0)) * (self.G.sum(1) == 0)
        z = rng.standard_normal((T, self.n)) @ Lz.T; xi = rng.standard_normal((T, self.ns)) * qe; eps = rng.standard_normal((T, self.n)) * np.sqrt(np.diag(self.R))
        s0 = np.zeros(self.ns)
        for a, b in enumerate(self.blocks):                              # start the stationary states at a draw from their stationary law (u: approximately)
            for j, k in zip(b["e"], b["ks"]): s0[j] = rng.normal() * np.sqrt(self.na[a, k])
        return _sim(self.A, self.G, self.C, z, xi, eps, s0)


def dare(A, C, Q, R, tol=1e-12, it=80):
    """Predicted steady-state covariance P = A P A' - A P C' (C P C' + R)^-1 C P A' + Q by structure-preserving doubling; residual checked."""
    n = len(A); Ak, Gk, Hk = A.T.copy(), C.T @ np.linalg.solve(R, C), Q.copy(); I = np.eye(n)
    for _ in range(it):
        Wm = I + Gk @ Hk; WA = np.linalg.solve(Wm, Ak); WG = np.linalg.solve(Wm, Gk)
        Hn = Hk + Ak.T @ Hk @ WA; Gk = Gk + Ak @ WG @ Ak.T; Ak = Ak @ WA; Hn = .5 * (Hn + Hn.T); Gk = .5 * (Gk + Gk.T)
        d = np.abs(Hn - Hk).max() / max(np.abs(Hn).max(), 1e-300); Hk = Hn
        if d < tol: break
    P = .5 * (Hk + Hk.T)
    ric = lambda P: A @ P @ A.T - A @ P @ C.T @ np.linalg.solve(C @ P @ C.T + R, C @ P @ A.T) + Q
    for _ in range(20): P = ric(P); P = .5 * (P + P.T)                    # polish (doubling leaves round-off of order 1e-8)
    rel = np.abs(ric(P) - P).max() / np.abs(P).max(); k = 0
    while rel >= 1e-7 and k < 5000:                                        # added 2026-11-27: slow closed-loop modes (spectral radius ~1) can leave the
        for _ in range(50): P = ric(P); P = .5 * (P + P.T)                # residual just above 1e-7 after 20 steps; polish longer only then, so filters
        k += 50; rel = np.abs(ric(P) - P).max() / np.abs(P).max()         # that already passed are unchanged bit for bit
    assert rel < 1e-7, f"DARE residual {rel:.2e}"
    return P


@nb.njit(cache=True)
def _sim(A, G, C, z, xi, eps, s0):
    """Compiled simulation loop for SS.simulate."""
    T, n = z.shape; ns = len(s0); s = s0.copy(); y = np.empty((T, n))
    for t in range(T):
        s = A @ s + G @ z[t] + xi[t]; y[t] = C @ s + eps[t]
    return y


@nb.njit(cache=True)
def _filter(Y, mask, A, C, K, Sinv, Q, R, Pp_ss, Prj, s0, D, ff):
    """Augmented filter (de Jong 1991): steady-state gain for the state given the day constants beta (shifts along D, A D = D, never driven by noise),
    plus their running GLS estimate from the innovations. Returns Prj @ (corrected s_t|t) for every t, the steps run time-varying, and beta at the end."""
    T, n = Y.shape; ns = A.shape[0]; k = Prj.shape[0]; q = D.shape[1]; out = np.empty((T, k)); tv = np.zeros(T, np.bool_)
    rows, cols = np.nonzero(A); vals = np.empty(len(rows))
    for i in range(len(rows)): vals[i] = A[rows[i], cols[i]]
    s = s0.copy(); Lam = np.zeros((ns, q)); info = np.zeros((q, q)); score = np.zeros(q); beta = np.zeros(q)
    P = Pp_ss.copy(); steady = True; scale = np.abs(Pp_ss).max()
    for t in range(T):
        sp = np.zeros(ns); AL = np.zeros((ns, q))                             # predict (sparse A)
        for i in range(len(rows)):
            sp[rows[i]] += vals[i] * s[cols[i]]; AL[rows[i]] += vals[i] * Lam[cols[i]]
        if t == 0: sp = s0.copy()
        ok = mask[t]
        if steady and ok.all():
            v = Y[t] - C @ sp; E = C @ (D - AL); SE = Sinv @ E
            s = sp + K @ v; Lam = AL + K @ E; info = ff * info + E.T @ SE; score = ff * score + SE.T @ v
        else:
            if steady: P = Pp_ss.copy(); steady = False
            elif t > 0: P = A @ P @ A.T + Q
            idx = np.flatnonzero(ok); Ci = C[idx]; S = Ci @ P @ Ci.T
            for a in range(len(idx)): S[a, a] += R[idx[a], idx[a]]
            Kt = np.linalg.solve(S, Ci @ P).T; v = Y[t, idx] - Ci @ sp; E = Ci @ (D - AL); SE = np.linalg.solve(S, E)
            s = sp + Kt @ v; Lam = AL + Kt @ E; info = ff * info + E.T @ SE; score = ff * score + SE.T @ v
            P = P - Kt @ Ci @ P; P = .5 * (P + P.T); tv[t] = True
            if ok.all():                                                     # back to steady state once the next predicted covariance matches it
                Pn = A @ P @ A.T + Q
                if np.abs(Pn - Pp_ss).max() < 1e-9 * scale: steady = True
        if q > 0: beta = np.linalg.solve(info + 1e-300 * np.eye(q), score)
        out[t] = Prj @ (s + (D - Lam) @ beta)
    return out, tv, beta


def run(ss, Y, mask, Prj, ff=1.0):
    """Filter levels Y (T x n, bp) with validity mask (T x n). The state starts at the first observation (P_a = y_a,0, the rest 0); the day constants are diffuse.
    ff = 1 is the exact filter; ff < 1 discounts old information on the day constants (a DIAGNOSTIC only, not part of the frozen model)."""
    s0 = np.zeros(ss.ns)
    for a, b in enumerate(ss.blocks): s0[b["P"]] = Y[0, a]
    Sinv = np.linalg.inv(ss.C @ ss.Pp @ ss.C.T + ss.R)
    return _filter(np.ascontiguousarray(Y), np.ascontiguousarray(mask), ss.A, ss.C, ss.K, Sinv, ss.Q, ss.R, ss.Pp, np.ascontiguousarray(Prj), s0, np.ascontiguousarray(ss.D), float(ff))


def from_json(day_json, kind_key, u, rn, w, K=2, noise=99, kind="four"):
    """Stage-2 parameter vector from a stored day fit (B, s2, na); zero variances map to a log of -inf, so they are clipped to exp(-60)."""
    rec = day_json[kind_key]; B, s2, na = (np.asarray(rec[k], float) for k in ("B", "s2", "na"))
    th = np.concatenate([B.ravel(), .5 * np.log(np.maximum(s2, 1e-52)), .5 * np.log(np.maximum(na, 1e-52)).ravel()]); return th
