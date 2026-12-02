"""Small helpers used by both fit stages and the walk-forward.

  fit_lm        the Levenberg-Marquardt optimiser of both fit stages
  parzen        the Parzen lag window (used to estimate the moment covariance)
  DEV, dates    the 4 development days, and all 64 days of 2022 the model is fitted on
  pin_to_cpus   pins a process to the CPUs in the WP6_CPU_MASK environment variable, for running fits in parallel
"""
import os

import numpy as np

DEV = ["2022-01-24", "2022-02-24", "2022-07-12", "2022-08-11"]


def dates():
    """The 64 days of 2022 the model is fitted on: the 4 development days plus the 60 in derived/wp7/u5_confirm_days_lf.txt."""
    return sorted(set(DEV + open(r"G:\580Project\derived\wp7\u5_confirm_days_lf.txt").read().split()))


def parzen(u):
    """Parzen lag window: 1 at u = 0, falling smoothly to 0 at |u| = 1."""
    u = np.abs(u)
    return np.where(u <= 0.5, 1 - 6 * u ** 2 + 6 * u ** 3, np.where(u <= 1, 2 * (1 - u) ** 3, 0.0))


def fit_lm(R, th0, max_iter=4000, tol=1e-11, atol=1e-7, lam0=1e-3, bounds=30.0, floor=1e-9):
    """Levenberg–Marquardt: minimise 0.5 |R.resid(θ)|² from th0, with θ clipped to ±bounds (R provides resid and jac).
    Two safeguards needed on real data: (1) the damping scale diag(JᵀJ) has a floor of floor·max(diag), so a coordinate
    at the ±bounds cap (whose Jacobian column is ~0) cannot make the damped system singular; (2) it stops when the cost
    decrease is below tol (relative) or atol (absolute) on 3 consecutive steps.
    Returns (θ, cost, n_iter, converged)."""
    th = np.asarray(th0, float).copy()
    r = np.asarray(R.resid(th))
    cost = 0.5 * r @ r
    lam = lam0
    small = 0
    for it in range(max_iter):
        J = np.asarray(R.jac(th))
        g = J.T @ r
        H = J.T @ J
        dg = np.diag(H).copy()
        dg = np.maximum(dg, floor * dg.max())
        improved = False
        for _ in range(40):
            try:
                step = np.linalg.solve(H + lam * np.diag(dg), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            new = np.clip(th + step, -bounds, bounds)
            rn = np.asarray(R.resid(new))
            cn = 0.5 * rn @ rn
            if np.isfinite(cn) and cn < cost:
                improved = True
                break
            lam *= 10
        if not improved:
            return th, cost, it, True
        dec = cost - cn
        th, r, cost = new, rn, cn
        lam = max(lam / 10, 1e-12)
        small = small + 1 if (dec < tol * cost or dec < atol) else 0
        if small >= 3:
            return th, cost, it + 1, True
    return th, cost, max_iter, False


def pin_to_cpus():
    """Bind this process to the logical CPUs in env WP6_CPU_MASK (Windows): the BLAS and XLA thread pools
    ignore the thread-count variables partly, so the launcher gives each worker one physical core."""
    mask = os.environ.get("WP6_CPU_MASK")
    if mask and os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), int(mask, 0))
