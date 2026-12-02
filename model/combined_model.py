r"""The state-space model of QQQ and its largest stocks, and its two-stage fit. This is the core of the project.

Series: 0 = QQQ, 1..15 = the 15 largest holdings (GOOG and GOOGL together as ALPHABET), 16 = REST, the rest of the
index. Prices are log mids in basis points on a 10 ms grid.

How the model works
  News    Two common factors move every stock (loadings B), and each stock also has its own news (variance s2).
          QQQ's news is the index-weighted sum of its stocks' news (weights w).
  Delay   A news shock reaches series a's price over time through its delay distribution
          g_a(s) = sum_m c_m (1 - rho_m) rho_m^s: an immediate jump (m = 0) plus exponentials at speeds rho_m.
          These shapes are "how fast each stock reacts to news".
  Noise   Each quote also carries white noise and fading noise (AR(1) at the fixed speeds NGRID), which never
          moves the fair value.
Together these give closed-form cross-covariances of the 10 ms returns, C_ab(l) = E[r_a,t r_b,t+l]. The fit matches
them to the data's, summed over bins of lags (POS to 1.9 s, plus EXT to 60 s in stage 1).

How it is fitted
  Stage 1 (Shape)          The delay shapes, from the cross-covariances of many 2022 days pooled. The final model
                           uses kind "four" (a jump plus four exponentials) fitted on the third 2022 regime (REG).
  Stage 2 (Model, stage2)  With the shapes fixed, one day's loadings B, own-news variances s2 and noise amplitudes,
                           by generalised least squares weighted with the day's own moment covariance (weights, whiten).

The other options (kind "one" or "two", own "delta", universe "u5") are variants from developing the model. The 2022
fit runs several of them, and the frozen shapes were refined from a pool that included the "delta" variant

"""
import os, sys
import numpy as np, jax, jax.numpy as jnp
import fit_tools as FT
jax.config.update("jax_enable_x64", True)
FINE = r"G:\580Project\derived\wp7\fine"; OUT = r"G:\580Project\derived\wp7\comb"
POS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7), (7, 9), (9, 11), (11, 16), (16, 26), (26, 41), (41, 71), (71, 111), (111, 191)]        # stage 2: to 1.9 s
EXT = [(191, 401), (401, 1001), (1001, 3001), (3001, 6001)]                                                                                 # stage 1 only
EPS = 1e-12
NGRID = np.array([10., 30., 100., 300., 1000., 3000.])         # ms: fixed speeds of the fading-noise spectrum (non-negative amplitudes, fitted per day)
TCAP = 20_000.0                                                # ms: cap on the slowest response time constant (a longer one is not separable from 60 s)
KW = 1000                                                      # Bartlett lag window (10 s)
REG = [("R1", "2022-01-01", "2022-06-05"), ("R2", "2022-06-06", "2022-07-17"), ("R3", "2022-07-18", "2022-12-31")]
FIVE = ["AAPL", "MSFT", "ALPHABET", "AMZN", "TSLA"]


def bins(ext):
    """Lag bins as (sign, lo, hi): the POS bins, plus EXT when ext is true. Negative bins mirror the positive ones."""
    p = POS + (EXT if ext else []); return [(-1, a, b) for a, b in p[:0:-1]] + [(1, a, b) for a, b in p]           # (sign, lo, hi): negative ones are mirrored


def regime(d):
    """Index (0, 1 or 2) of the 2022 regime in REG that contains date d."""
    return next(i for i, (_, a, b) in enumerate(REG) if a <= d <= b)


class Day:
    """One day's moments: G[a, b, 0..6000], GO, GE, v, w, T. univ 'u15' or 'u5' (REST5 = weighted average of the other u15 series and REST)."""
    def __init__(self, d, univ="u15"):
        z = np.load(os.path.join(FINE, d + ".npz")); self.d, self.T, self.w0, nm = d, int(z["T"]), z["w"], [str(x) for x in z["names"]]
        Gm, GO, GE, v = (z[k].astype(float) for k in ("G", "GO", "GE", "v")); ix = [0] + [1 + nm.index(s) for s in FIVE] if univ == "u5" else None
        if univ == "u5":
            o = [i for i in range(len(nm)) if nm[i] not in FIVE]; A = np.zeros((7, 17)); w = self.w0
            for r, i in enumerate(ix): A[r, i] = 1
            for i in o: A[6, 1 + i] = w[i] / w[o].sum()
            Gm, GO, GE = (np.einsum("ab,bcl,dc->adl", A, g, A, optimize=True) for g in (Gm, GO, GE)); self.w = np.array([w[nm.index(s)] for s in FIVE] + [w[o].sum()]); self.names = FIVE + ["REST5"]
            v = np.column_stack([v[:, ix], (v[:, [1 + i for i in o]] * w[o] ** 2).sum(1)]) if False else np.column_stack([v[:, ix], v[:, [1 + i for i in o]] @ (w[o] / w[o].sum())])
        else: self.w, self.names = self.w0, nm
        self.G, self.GO, self.GE, self.v, self.n = Gm, GO, GE, v, Gm.shape[0]

    def c_full(self, L):                                         # C[a, b, l + L], l = -L..L
        return np.concatenate([self.G[:, :, L:0:-1].transpose(1, 0, 2), self.G[:, :, :L + 1]], 2)

    def scale(self):
        """Variance of QQQ's 60 s return implied by the day's moments. Puts days on one scale when they are pooled."""
        K = self.G[0, 0]; h = 6000; return 2 * (K[1:h] * (h - np.arange(1, h))).sum() + h * K[0]


def pairs(n):
    """Moment list: (a, b, sign, lo, hi): all a <= b; own pairs use the non-negative bins only (signed ones for the others)."""
    out = []
    for a in range(n):
        for b in range(a, n):
            for s, lo, hi in bins(False):
                if a == b and s < 0: continue
                out.append((a, b, s, lo, hi))
    return np.array(out)


def binned(Gx, m):                                              # sample binned moments from G[a, b, 0..]
    """Sample binned moments: for each row (a, b, sign, lo, hi) of m, the sum of C_ab over the bin's lags."""
    P = np.concatenate([np.zeros(Gx.shape[:2] + (1,)), np.cumsum(Gx, 2)], 2)
    a, b, s, lo, hi = m.T; x, y = np.where(s > 0, a, b), np.where(s > 0, b, a); return P[x, y, hi] - P[x, y, lo]


# ------------------------------------------------------------------------------------------------ kernels
def geo(rho, lo, hi):
    """Sum of rho^l over l in [lo, hi)."""
    return (jnp.power(rho, lo) - jnp.power(rho, hi)) / (1 - rho)


def k_bin(cx, rx, cy, ry, lo, hi):
    """Sum over l in [lo, hi) of K_xy(l) = sum_s g_x(s) g_y(s+l); c, r shapes (..., 3), lo, hi shape (...)."""
    ax, ay = cx * (1 - rx), cy * (1 - ry)
    return jnp.sum(ax[..., :, None] * ay[..., None, :] * geo(ry, lo[..., None], hi[..., None])[..., None, :] / (1 - rx[..., :, None] * ry[..., None, :]), axis=(-2, -1))


def cap(t):
    """Smooth cap at TCAP on a time constant t in ms (about t when t is well below TCAP)."""
    return TCAP * t / (t ** 4 + TCAP ** 4) ** .25                # smooth cap (t -> t when t << TCAP)


def comps(u):
    """u (n, 4): logits of J and c1 against c2, log tau1 (ms), log (tau2/tau1 - 1)."""
    z = jnp.concatenate([u[:, :2], jnp.zeros((u.shape[0], 1))], 1); c = jax.nn.softmax(z, axis=1); t1 = jnp.exp(u[:, 2]); t2 = cap(t1 * (1 + jnp.exp(u[:, 3])))
    return c, jnp.stack([jnp.full(u.shape[0], EPS), jnp.exp(-10 / t1), jnp.exp(-10 / t2)], 1)


def comps_one(u):                                                # one exponential only (the old one-speed shape)
    """Delay shape with a single exponential and no jump (the old one-speed model)."""
    c = jnp.stack([jnp.zeros(u.shape[0]), jnp.ones(u.shape[0]), jnp.zeros(u.shape[0])], 1); t = jnp.exp(u[:, 2])
    return c, jnp.stack([jnp.full(u.shape[0], EPS), jnp.exp(-10 / t), jnp.full(u.shape[0], .5)], 1)


def comps_m(u, q):
    """u (n, 2q): q exponentials: q logits (jump, c1 .. c(q-1) against c_q), log tau1 (ms), then log (tau_k / tau_(k-1) - 1)."""
    z = jnp.concatenate([u[:, :q], jnp.zeros((u.shape[0], 1))], 1); c = jax.nn.softmax(z, axis=1); t = [jnp.exp(u[:, q])]
    for k in range(1, q): t.append(cap(t[-1] * (1 + jnp.exp(u[:, q + k]))))
    return c, jnp.stack([jnp.full(u.shape[0], EPS)] + [jnp.exp(-10 / x) for x in t], 1)


NPAR = {"one": 4, "two": 4, "three": 6, "four": 8}


def cmp(u, kind):
    """Shape parameters u -> (weights c, speeds rho) of the delay distribution, for kind 'one', 'two', 'three' or 'four'."""
    u = u.reshape(-1, NPAR[kind]); return comps_one(u) if kind == "one" else comps(u) if kind == "two" else comps_m(u, {"three": 3, "four": 4}[kind])


# ------------------------------------------------------------------------------------------------ stage 1
class Shape:
    """Pooled cross-covariances (pairs a < b) of several days -> delay distributions. Residuals are weighted by 1/sd over the days; amplitude per pair profiled out."""
    def __init__(self, days, kind="two", own="g"):
        self.n = days[0].n; n = self.n; self.kind, self.own = kind, own; pr = [(a, b) for a in range(n) for b in range(a + 1, n)]; B = bins(True); nb = len(B)
        m = np.array([(a, b, s, lo, hi) for a, b in pr for s, lo, hi in B]); Y = np.array([binned(D.G, m) / D.scale() for D in days]); self.Y = Y
        y = Y.mean(0); se = Y.std(0, ddof=1) / np.sqrt(len(Y)); se = np.maximum(se, .2 * np.median(se.reshape(-1, nb), 1)[:, None].repeat(nb, 1).ravel() if False else se * 0 + np.percentile(se, 5))
        self.y, self.se, self.nb = jnp.asarray(y.reshape(-1, nb)), jnp.asarray(se.reshape(-1, nb)), nb
        a, b, s, lo, hi = m.T; self.x, self.yb = jnp.asarray(np.where(s > 0, a, b).reshape(-1, nb)), jnp.asarray(np.where(s > 0, b, a).reshape(-1, nb)); self.lo, self.hi = jnp.asarray(lo.reshape(-1, nb).astype(float)), jnp.asarray(hi.reshape(-1, nb).astype(float))
        self.isq = jnp.asarray((a == 0).reshape(-1, nb)[:, :1]); self._r = jax.jit(self._resid); self._j = jax.jit(jax.jacfwd(self._resid))

    def model(self, u):
        """Model binned cross-covariances of every pair for shape parameters u (before each pair's amplitude)."""
        c, r = cmp(u, self.kind); return k_bin(c[self.x], r[self.x], c[self.yb], r[self.yb], self.lo, self.hi)

    def _resid(self, u):
        """Residual weighted by 1/sd, with each pair's amplitude profiled out (own 'delta': two amplitudes for QQQ pairs)."""
        k = self.model(u) / self.se; y = self.y / self.se; A = jnp.sum(k * y, 1) / jnp.sum(k * k, 1)
        if self.own == "g": return (y - A[:, None] * k).ravel()
        c, r = cmp(u, self.kind)                      # QQQ pairs: common part + own news (stock at once, QQQ through g_Q): two amplitudes
        dc = jnp.zeros(c.shape[1]).at[0].set(1.0); dr = jnp.full(c.shape[1], .5).at[0].set(EPS); isx, isy = self.x == 0, self.yb == 0
        cx = jnp.where(isx[..., None], c[self.x], dc); rx = jnp.where(isx[..., None], r[self.x], dr); cy = jnp.where(isy[..., None], c[self.yb], dc); ry = jnp.where(isy[..., None], r[self.yb], dr)
        q = k_bin(cx, rx, cy, ry, self.lo, self.hi) / self.se * self.isq
        kk, qq, kq, ky, qy = (jnp.sum(z, 1) for z in (k * k, q * q + 1e-12 * self.isq + (1 - self.isq) / self.nb, k * q, k * y, q * y)); det = kk * qq - kq ** 2; A1, A2 = (qq * ky - kq * qy) / det, (kk * qy - kq * ky) / det
        return (y - A1[:, None] * k - A2[:, None] * q).ravel()

    def resid(self, u):
        """Residual vector (compiled)."""
        return self._r(jnp.asarray(u))
    def jac(self, u):
        """Jacobian of the residual (compiled)."""
        return self._j(jnp.asarray(u))

    def fit(self, starts=6, seed=0):
        """Fit the shapes from `starts` random starts and keep the best. Returns (shape parameters, one row per series; cost)."""
        rng = np.random.default_rng(seed); best = None
        for _ in range(starts):
            q = {"one": 2, "two": 2, "three": 3, "four": 4}[self.kind]; u = np.column_stack([rng.normal(0, 1, (self.n, q)), np.log(rng.uniform(8, 100, self.n)), np.log(rng.uniform(3, 30, (self.n, q - 1)))])
            th, cost, it, ok = FT.fit_lm(self, u.ravel(), max_iter=600, bounds=14.0)
            if best is None or cost < best[1]: best = (th, cost)
        return best[0].reshape(self.n, NPAR[self.kind]), best[1]


def noise_basis(rho):                                            # bins of the return autocovariance of a level noise: AR(1) with unit variance, speed rho; white if rho None
    """Binned return autocovariance of a unit-variance level noise: AR(1) with speed rho, or white if rho is None."""
    out = []
    for lo, hi in POS:
        l = np.arange(lo, hi)
        if rho is None: out.append(np.where(l == 0, 2.0, np.where(l == 1, -1.0, 0.0)).sum())
        else: out.append(np.where(l == 0, 2 * (1 - rho), -(1 - rho) ** 2 * rho ** np.maximum(l - 1, 0)).sum())
    return np.array(out)


# ------------------------------------------------------------------------------------------------ weighting
def weights(day, m):
    """Bartlett covariance of the binned moments from the day's own cross-covariances (Parzen-tapered), scaled by quarticity."""
    n, Lx = day.n, max(h for _, h in POS) - 1; Kt = KW + 2 * Lx; Cf = day.c_full(Kt)
    Cf = Cf * FT.parzen(np.arange(-Kt, Kt + 1) / KW)[None, None, :]; Gf = Cf.reshape(n * n, -1); k0 = np.arange(-KW, KW + 1) + Kt; P_ = Gf[:, k0]; D = 2 * Lx; X = np.empty((2 * D + 1, n * n, n * n))
    for j, d in enumerate(range(-D, D + 1)): X[j] = P_ @ Gf[:, k0 + d].T
    Xf = X.reshape(2 * D + 1, -1); B = bins(False); key = {}; groups = {}
    for j, (a, b, s, lo, hi) in enumerate(m): groups.setdefault((int(s), int(lo), int(hi)), []).append(j)
    gl = list(groups.items()); S = np.empty((len(m), len(m)))

    def rng_(s, lo, hi): return np.arange(lo, hi) * s                                                           # the lags of a bin
    for (s1, lo1, hi1), j1 in gl:
        a1, b1 = m[j1, 0], m[j1, 1]; l1 = rng_(s1, lo1, hi1)
        l2s = [rng_(*g) for g, _ in gl]
        Y1s = np.array([np.bincount((l2[None] - l1[:, None] + D).ravel(), minlength=2 * D + 1) for l2 in l2s], float) @ Xf; Y2s = np.array([np.bincount((-(l1[:, None] + l2[None]) + D).ravel(), minlength=2 * D + 1) for l2 in l2s], float) @ Xf
        for ig, (_, j2) in enumerate(gl):
            a2, b2 = m[j2, 0], m[j2, 1]; Y1, Y2 = Y1s[ig].reshape(n * n, n * n), Y2s[ig].reshape(n * n, n * n)
            S[np.ix_(j1, j2)] = Y1[a1[:, None] * n + a2[None], b1[:, None] * n + b2[None]] + Y2[a1[:, None] * n + b2[None], b1[:, None] * n + a2[None]]
    S = .5 * (S + S.T) / day.T; v = day.v / day.v.mean(0); q = np.sqrt((v[:, m[:, 0]] * v[:, m[:, 1]]).mean(0)); return S * np.outer(q, q)


def whiten(S):
    """Inverse Cholesky factor of S, adding the smallest diagonal jitter that makes S positive definite. Returns (L^-1, jitter)."""
    d = np.mean(np.diag(S)); j = 0.0
    while True:
        try: L = np.linalg.cholesky(S + j * d * np.eye(len(S))); return np.linalg.inv(L), j
        except np.linalg.LinAlgError: j = max(j * 10, 1e-10)


# ------------------------------------------------------------------------------------------------ stage 2
class Model:
    """theta = [B (N x K) | log sigma (N) | log amplitudes: white, ar1, ar2 (n x 3)]; shapes and noise speeds fixed. own: 'g' or 'delta'."""
    def __init__(self, u, rn, w, K=2, own="g", noise=99, kind="two"):
        self.n = u.shape[0]; self.N = self.n - 1; self.K, self.own, self.w, self.noise = K, own, jnp.asarray(w), noise; self.c, self.r = (jnp.asarray(x) for x in cmp(jnp.asarray(u), kind)); wd = self.c.shape[1]
        self.hc, self.hr = (self.c, self.r) if own == "g" else (jnp.tile(jnp.array([[1.0] + [0.0] * (wd - 1)]), (self.n, 1)), jnp.tile(jnp.array([[EPS] + [.5] * (wd - 1)]), (self.n, 1)))
        self.m = pairs(self.n); a, b, s, lo, hi = self.m.T; x, y = np.where(s > 0, a, b), np.where(s > 0, b, a); self.x, self.y, self.a, self.b = (jnp.asarray(z) for z in (x, y, a, b)); self.lo, self.hi = jnp.asarray(lo.astype(float)), jnp.asarray(hi.astype(float))
        self.kc = k_bin(self.c[self.x], self.r[self.x], self.c[self.y], self.r[self.y], self.lo, self.hi)                                       # common news
        # own news of stock i reaches i with h_i and QQQ with g_Q; QQQ is series 0
        cq, rq, hc, hr = self.c, self.r, self.hc, self.hr
        isq = lambda v: (v == 0)
        self.kQ0 = k_bin(cq[jnp.zeros_like(self.x)], rq[jnp.zeros_like(self.x)], cq[jnp.zeros_like(self.x)], rq[jnp.zeros_like(self.x)], self.lo, self.hi)      # Q with Q, own news (through g_Q both times)
        cx = jnp.where(isq(self.x)[:, None], cq[self.x], hc[self.x]); rx = jnp.where(isq(self.x)[:, None], rq[self.x], hr[self.x]); cy = jnp.where(isq(self.y)[:, None], cq[self.y], hc[self.y]); ry = jnp.where(isq(self.y)[:, None], rq[self.y], hr[self.y])
        self.kown = k_bin(cx, rx, cy, ry, self.lo, self.hi)
        self.rn = np.asarray(rn)
        self.q = self.rn.shape[1] + 1; nb = np.zeros((len(self.m), self.n, self.q)); pos = {(lo, hi): i for i, (lo, hi) in enumerate(POS)}; NB = np.stack([np.stack([noise_basis(None)] + [noise_basis(r) for r in self.rn[q]], 1) for q in range(self.n)])
        for j, (a_, b_, s_, lo_, hi_) in enumerate(self.m):
            if a_ == b_: nb[j, a_] = NB[a_, pos[(lo_, hi_)]]
        nb[..., noise:] = 0; self.nb = jnp.asarray(nb); self.P = self.N * K + self.N + self.n * self.q; self.f = jax.jit(self.mom)

    def split(self, th):
        """theta -> (loadings B, own-news variances s2, noise amplitudes na)."""
        NK = self.N * self.K; return th[:NK].reshape(self.N, self.K), jnp.exp(2 * th[NK:NK + self.N]), jnp.exp(2 * th[NK + self.N:].reshape(self.n, self.q))

    def mom(self, th):
        """Model binned moments at theta: common news, plus own news, plus noise."""
        B, s2, na = self.split(th); Bq = self.w @ B; L = jnp.concatenate([Bq[None], B], 0); S = L @ L.T
        com = S[self.a, self.b] * self.kc
        qq = (self.a == 0) & (self.b == 0); qi = (self.a == 0) & (self.b > 0); ii = (self.a == self.b) & (self.a > 0)
        ss = jnp.concatenate([jnp.zeros(1), s2]); ww = jnp.concatenate([jnp.zeros(1), self.w])
        own = jnp.where(qq, jnp.sum(ww ** 2 * ss) * self.kQ0, 0.0) + jnp.where(qi, ww[self.b] * ss[self.b] * self.kown, 0.0) + jnp.where(ii, ss[self.a] * self.kown, 0.0)
        return com + own + jnp.einsum("jab,ab->j", self.nb, na)


class Residual:
    """Whitened stage-2 residual L^-1 (model moments - data moments) of a Model, and its Jacobian (JAX, compiled once)."""
    def __init__(self, model, y, Linv): self.M, self.y, self.Li = model, jnp.asarray(y), jnp.asarray(Linv); self._r = jax.jit(lambda t: self.Li @ (self.M.mom(t) - self.y)); self._j = jax.jit(jax.jacfwd(lambda t: self.Li @ (self.M.mom(t) - self.y)))
    def resid(self, t):
        """Residual vector at theta t."""
        return self._r(jnp.asarray(t))
    def jac(self, t):
        """Jacobian at theta t."""
        return self._j(jnp.asarray(t))


def start(model, day, seed):
    """Stage-2 starting values: loadings from the day's 60 s covariance, own-news variances from what is left, noise amplitudes by non-negative least squares; randomised by seed."""
    rng = np.random.default_rng(seed); N, n = model.N, model.n; Cf = day.G[:, :, 0] * 0; h = 6000; k = np.arange(1, h)
    S60 = (day.G[:, :, 1:h] + day.G[:, :, 1:h].transpose(1, 0, 2)) @ ((h - k) / h) + day.G[:, :, 0]                # 10 ms-return-equivalent covariance from 60 s returns
    Sx = .5 * (S60 + S60.T)[1:, 1:]; lam, V = np.linalg.eigh(Sx); B = V[:, ::-1][:, :model.K] * np.sqrt(np.maximum(lam[::-1][:model.K], 1e-9)); R, _ = np.linalg.qr(rng.normal(size=(model.K, model.K)))
    B = B @ R * np.exp(rng.normal(0, .3, B.shape)); sg = .5 * np.log(np.maximum(np.diag(Sx) - (B ** 2).sum(1), .1 * np.diag(Sx))) + rng.normal(0, .3, N)
    na = np.empty((n, model.q)); e = np.asarray(model.kc)                                                          # noise start: non-negative least squares of the own autocovariances
    for a in range(n):
        j = np.flatnonzero((model.m[:, 0] == a) & (model.m[:, 1] == a)); y = binned(day.G, model.m[j]); X = np.column_stack([e[j], np.asarray(model.nb)[j, a]]); ok = np.abs(X).sum(0) > 0; z = np.zeros(X.shape[1]); z[ok] = nnls(X[:, ok], y)
        na[a] = .5 * np.log(np.maximum(z[1:], 1e-3 * max(z.sum(), 1e-9)))
    return np.concatenate([B.ravel(), sg, (na + rng.normal(0, .3, (n, model.q))).ravel()])


def solve(R, M, th, rounds=4):
    """LM, then revive variances that ran off to zero (they can trap LM): reset them to 2% of their series' scale and refit, keep if lower."""
    th, cost, it, ok = FT.fit_lm(R, th, max_iter=1500, tol=1e-9, bounds=25.0); nk = M.N * M.K; y0 = np.asarray(R.y); va = np.array([y0[np.flatnonzero((M.m[:, 0] == a) & (M.m[:, 1] == a) & (M.m[:, 3] == 0))[0]] for a in range(M.n)])
    for _ in range(rounds):
        t = th.copy(); ls = .5 * np.log(.02 * va); t[nk:nk + M.N] = np.maximum(t[nk:nk + M.N], ls[1:] - 1); off = nk + M.N; t[off:] = np.maximum(t[off:].reshape(M.n, M.q), (ls - 1.5)[:, None]).ravel()
        if np.abs(t - th).max() < 1e-9: break
        t2, c2, i2, o2 = FT.fit_lm(R, t, max_iter=1500, tol=1e-9, bounds=25.0); it += i2
        if c2 < cost - 1e-3: th, cost, ok = t2, c2, o2
        else: break
    return th, cost, it, ok


def stage2(day, u, rn, W, K=2, own="g", noise=99, kind="two", starts=4, seed=0, hops=0):
    """Stage 2 on one day: solve from `starts` starting points (plus optional random hops from the best).
    Returns (Model, fits sorted by cost), each fit (cost, theta, iterations, converged)."""
    M = Model(u, rn, day.w, K, own, noise, kind); y = binned(day.G, M.m); R = Residual(M, y, W); fits = []
    for s in range(starts):
        th, cost, it, ok = solve(R, M, start(M, day, seed + s)); fits.append((cost, th, it, ok))
    rng = np.random.default_rng(seed + 99); fits.sort(key=lambda f: f[0]); nk = M.N * K
    for h in range(hops):                                         # perturb the best; keep improvements
        t = fits[0][1].copy(); t[:nk] = t[:nk] * np.exp(rng.normal(0, .3, nk)); t[nk:] = np.maximum(t[nk:], -12) + rng.normal(0, .5, M.P - nk); th, cost, it, ok = solve(R, M, t); fits.append((cost, th, it, ok)); fits.sort(key=lambda f: f[0])
    return M, fits


def floor(day, m, Linv):                                          # odd against even minutes: chi2 per moment / expected, with 4 S the covariance of their difference
    """Odd-minute against even-minute moments of the day: chi2 per moment of their difference, a check on the weighting (near 1 if it is right)."""
    d = binned(day.GO, m) - binned(day.GE, m); e = Linv @ d / 2; return float(e @ e / len(m))


# ------------------------------------------------------------------------------------------------ noise speeds (stage 1b) and predictions
def noise_speeds(days, u, own="g", kind="two"):
    """Per series: the two noise time constants (ms) and how well the pooled own autocovariances are described. Non-negative least squares inside a grid of speeds."""
    n = days[0].n; c, r = (np.asarray(z) for z in cmp(jnp.asarray(u), kind)); out = np.empty((n, 2)); fit = []
    nb = len(POS)
    g1, g2 = np.geomspace(10, 80, 8), np.geomspace(100, 3000, 12)
    for a in range(n):
        Y = np.array([binned(D.G, np.array([(a, a, 1, lo, hi) for lo, hi in POS])) / D.scale() for D in days]); y, se = Y.mean(0), np.maximum(Y.std(0, ddof=1) / np.sqrt(len(Y)), 1e-3 * np.abs(Y.mean(0)).max())
        ka = np.array([float(k_bin(jnp.asarray(c[a]), jnp.asarray(r[a]), jnp.asarray(c[a]), jnp.asarray(r[a]), jnp.asarray(float(lo)), jnp.asarray(float(hi)))) for lo, hi in POS]); cols = [ka, noise_basis(None)] + ([np.eye(nb)[0]] if own == "delta" and a > 0 else [])
        best = (np.inf, None)
        for t1 in g1:
            for t2 in g2:
                X = np.column_stack(cols + [noise_basis(np.exp(-10 / t1)), noise_basis(np.exp(-10 / t2))]) / se[:, None]; yy = y / se; b = nnls(X, yy); e = ((X @ b - yy) ** 2).sum()
                if e < best[0]: best = (e, (t1, t2))
        out[a] = np.exp(-10 / np.array(best[1])); fit.append((best[0], best[1]))
    return out, fit


def nnls(X, y):
    """Small non-negative least squares: best over all active sets (at most 6 columns)."""
    k = X.shape[1]; best = (np.inf, np.zeros(k))
    for mask in range(1, 1 << k):
        ix = [i for i in range(k) if mask >> i & 1]; b = np.linalg.lstsq(X[:, ix], y, rcond=None)[0]
        if (b >= 0).all():
            e = ((X[:, ix] @ b - y) ** 2).sum()
            if e < best[0]: z = np.zeros(k); z[ix] = b; best = (e, z)
    return best[1]


def full(M, th, L):
    """Model C_ab(l), l = 0..L (n, n, L+1)."""
    B, s2, na = (np.asarray(z) for z in M.split(jnp.asarray(th))); w = np.asarray(M.w); n = M.n; lb = np.concatenate([(w @ B)[None], B]); S = lb @ lb.T; l = jnp.arange(L + 1, dtype=float); out = np.empty((n, n, L + 1))
    wq = np.concatenate([[0.0], w]); ss = np.concatenate([[0.0], s2]); nz = np.zeros((n, L + 1)); ll = np.arange(L + 1)
    for a in range(n):
        for k in range(M.q if M.noise > 1 else 1):
            rho = 0 if k == 0 else M.rn[a, k - 1]; nz[a] += na[a, k] * (np.where(ll == 0, 2.0, np.where(ll == 1, -1.0, 0.0)) if k == 0 else np.where(ll == 0, 2 * (1 - rho), -(1 - rho) ** 2 * rho ** np.maximum(ll - 1, 0)))
    kk = lambda cx, rx, cy, ry: np.asarray(k_bin(jnp.tile(cx, (L + 1, 1)), jnp.tile(rx, (L + 1, 1)), jnp.tile(cy, (L + 1, 1)), jnp.tile(ry, (L + 1, 1)), l, l + 1))
    for a in range(n):
        for b in range(n):
            com = S[a, b] * kk(M.c[a], M.r[a], M.c[b], M.r[b])
            if a == 0 and b == 0: o = (wq ** 2 * ss).sum() * kk(M.c[0], M.r[0], M.c[0], M.r[0])
            elif a == 0 or b == 0:
                i = max(a, b); cx, rx = (M.c[a], M.r[a]) if a == 0 else (M.hc[a], M.hr[a]); cy, ry = (M.c[b], M.r[b]) if b == 0 else (M.hc[b], M.hr[b]); o = wq[i] * ss[i] * kk(cx, rx, cy, ry)
            elif a == b: o = ss[a] * kk(M.hc[a], M.hr[a], M.hc[a], M.hr[a])
            else: o = 0.0
            out[a, b] = com + o + (nz[a] if a == b else 0.0)
    return out


def agg(Cf, H):                                                  # covariance of H-step returns from C[a, b, 0..]; Cf (n, n, >= H)
    """Covariance of H-step returns from the 1-step cross-covariances Cf[a, b, 0..]."""
    k = np.arange(1, H); A = Cf[:, :, 1:H] @ (H - k); return H * Cf[:, :, 0] + A + A.T


EDGE = list(range(10)) + [10, 15, 25, 40, 70, 110, 190]; LF = 320


def features(Cf, i):
    """A (2k x 2k), b (2k x 2), v (2): features = own and QQQ past bins; targets = own next 10 and 100 steps. Cf[a, b, 0..]."""
    L = LF; two = lambda a, b: np.concatenate([Cf[b, a, L:0:-1], Cf[a, b, :L + 1]]); lo, hi = np.array(EDGE[:-1]), np.array(EDGE[1:]); nf = len(lo)
    class K:
        def __init__(s, c): s.s = np.concatenate([[0.0], np.cumsum(c)]); s.P = np.concatenate([[0.0], np.cumsum(s.s[1:])]); s.o = L + 1
        def rect(s, a, b, a2, b2):
            g = lambda n: s.P[n + s.o - 1]; return g(b - a2) - g(b - b2) - g(a - a2) + g(a - b2)
    kk = {(x, y): K(two(x, y)) for x in (0, i) for y in (0, i)}; A = np.zeros((2 * nf, 2 * nf)); b = np.zeros((2 * nf, 2))
    for p, x in enumerate((i, 0)):
        for q, y in enumerate((i, 0)): A[p * nf:(p + 1) * nf, q * nf:(q + 1) * nf] = kk[(x, y)].rect(lo[:, None], hi[:, None], lo[None], hi[None])
        for h, H in enumerate((10, 100)): b[p * nf:(p + 1) * nf, h] = kk[(x, i)].rect(lo, hi, np.full(nf, -H), np.zeros(nf, int))
    v = np.array([kk[(i, i)].rect(0, H, 0, H) for H in (10, 100)]); return A, b, v


def r2_next(Cfit, Cnext, n):
    """Mean over series 1..n-1 of the R2 on the next day's covariances of the predictor built from Cfit (model or data)."""
    R = np.empty((n - 1, 2))
    for i in range(1, n):
        A, b, _ = features(Cfit, i); An, bn, vn = features(Cnext, i); be = np.linalg.solve(A + 1e-9 * np.trace(A) / len(A) * np.eye(len(A)), b)
        R[i - 1] = 1 - (vn - 2 * (be * bn).sum(0) + np.einsum("jk,jl,lk->k", be, An, be)) / vn
    return R


def grid_rn(n):
    """The fixed fading-noise speeds NGRID for n series, as AR(1) coefficients per 10 ms step."""
    return np.tile(np.exp(-10 / NGRID), (n, 1))
