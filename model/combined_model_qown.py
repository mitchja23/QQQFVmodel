r"""The final model: combined_model.Model plus QQQ's own news.

In combined_model.Model, QQQ's news is exactly the index-weighted sum of its stocks' news. Any QQQ move the stocks do
not confirm can then only be noise, so the filter forecasts every QQQ-basket gap to close. This adds one term: QQQ's
own news, white with variance s2q per 10 ms step, delayed through QQQ's own delay shape and independent of everything
else. 


Parameters: theta = [combined_model theta (B | log sigma | log noise amplitudes) | log sigma_q], s2q = exp(2 theta[-1]).
The weighting, whitening, optimiser and revival of variances are combined_model's, applied to the longer vector.
"""
import numpy as np, jax, jax.numpy as jnp
import fit_tools as FT
import combined_model as W


class ModelQ(W.Model):
    """combined_model.Model plus QQQ's own news. split / full of the parent take theta[:-1]."""
    def __init__(self, u, rn, w, K=2, own="g", noise=99, kind="four"):
        assert own == "g", "Amendment 2 is defined for own news delayed like common news (rung four) only"
        super().__init__(u, rn, w, K, own, noise, kind)
        self.P = self.P + 1
        self.qq = jnp.asarray((self.m[:, 0] == 0) & (self.m[:, 1] == 0))
        self.f = jax.jit(self.mom)

    def split_q(self, th):
        """theta -> (B, s2, na, s2q)."""
        B, s2, na = W.Model.split(self, th[:-1]); return B, s2, na, jnp.exp(2 * th[-1])

    def mom(self, th):
        """Model binned moments: the parent's, plus s2q times QQQ's own-news kernel on the QQQ-QQQ moments."""
        return W.Model.mom(self, th[:-1]) + jnp.where(self.qq, jnp.exp(2 * th[-1]) * self.kQ0, 0.0)


def full_q(M, th, L):
    """Model C_ab(l), l = 0..L, with QQQ's own news added on [0, 0]."""
    out = W.full(M, np.asarray(th)[:-1], L); s2q = float(np.exp(2 * th[-1])); l = jnp.arange(L + 1, dtype=float)
    k = np.asarray(W.k_bin(jnp.tile(M.c[0], (L + 1, 1)), jnp.tile(M.r[0], (L + 1, 1)), jnp.tile(M.c[0], (L + 1, 1)), jnp.tile(M.r[0], (L + 1, 1)), l, l + 1))
    out[0, 0] += s2q * k; return out


def qqq_lag0(M, y):
    """Sample QQQ lag-0 return variance (first QQQ-QQQ bin)."""
    return float(y[np.flatnonzero((M.m[:, 0] == 0) & (M.m[:, 1] == 0) & (M.m[:, 3] == 0))[0]])


def sq_for_share(M, y, share):
    """log sigma_q at which QQQ's own news would carry this share of QQQ's lag-0 return variance."""
    j = np.flatnonzero((M.m[:, 0] == 0) & (M.m[:, 1] == 0) & (M.m[:, 3] == 0))[0]
    return .5 * np.log(max(share * qqq_lag0(M, y) / float(M.kQ0[j]), 1e-30))


def solve_q(R, M, th, rounds=4):
    """combined_model.solve for the longer theta: LM, then revive variances that ran off to zero (sigma_q included); keep only if lower."""
    th, cost, it, ok = FT.fit_lm(R, th, max_iter=1500, tol=1e-9, bounds=25.0); nk = M.N * M.K; y0 = np.asarray(R.y)
    va = np.array([y0[np.flatnonzero((M.m[:, 0] == a) & (M.m[:, 1] == a) & (M.m[:, 3] == 0))[0]] for a in range(M.n)])
    for _ in range(rounds):
        t = th.copy(); ls = .5 * np.log(.02 * va); t[nk:nk + M.N] = np.maximum(t[nk:nk + M.N], ls[1:] - 1); off = nk + M.N
        t[off:-1] = np.maximum(t[off:-1].reshape(M.n, M.q), (ls - 1.5)[:, None]).ravel(); t[-1] = max(t[-1], sq_for_share(M, y0, .02))
        if np.abs(t - th).max() < 1e-9: break
        t2, c2, i2, o2 = FT.fit_lm(R, t, max_iter=1500, tol=1e-9, bounds=25.0); it += i2
        if c2 < cost - 1e-3: th, cost, ok = t2, c2, o2
        else: break
    return th, cost, it, ok


def stage2_q(day, u, rn, Li, th_four, K=2, kind="four", random_starts=2, seed=0):
    """Stage 2 of the amended model on one day.
    Starts: the day's frozen-model fit th_four with s2q at 1e-6, 5% and 20% of QQQ's lag-0 variance (the first is the frozen fit itself, so the amended
    cost can only be lower or equal: the models are nested), plus random_starts starts from combined_model.start with s2q at 10%.
    Returns (M, fits sorted by cost): each fit (cost, theta, iterations, converged, start label)."""
    M = ModelQ(u, rn, day.w, K, "g", 99, kind); y = W.binned(day.G, M.m); R = W.Residual(M, y, Li); fits = []
    for lab, share in (("four+1e-6", 1e-6), ("four+5%", .05), ("four+20%", .2)):
        th, cost, it, ok = solve_q(R, M, np.concatenate([th_four, [sq_for_share(M, y, share)]])); fits.append((cost, th, it, ok, lab))
    rng = np.random.default_rng(seed)
    for s in range(random_starts):
        t0 = np.concatenate([W.start(M, day, seed + s), [sq_for_share(M, y, .1) + rng.normal(0, .3)]])
        th, cost, it, ok = solve_q(R, M, t0); fits.append((cost, th, it, ok, f"random{s}"))
    fits.sort(key=lambda f: f[0]); return M, fits
