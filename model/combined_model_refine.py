r"""Refines the stage-1 delay shapes. This wrote the frozen shapes the final model uses.

combined_model_run.py fits each shape from 5 random starts, and the costs differ between folds by more than the folds'
data do: the optimiser stopped in different local minima. This refits every fold of one regime starting from the best
of all folds' solutions (for g4, also those of d4, which nests it) and keeps the lowest cost. The model, data and
weighting are unchanged.
Usage: combined_model_refine.py <univ> <regime>        (the final model: u15, regime 2)
Output: shape_<univ>_<conf>_<regime>_<fold>.v2.npz next to the originals in derived/wp7/comb.
        shape_u15_g4_2_9.v2.npz is the frozen shape every 2023 day uses.
"""
import os, sys, time
import numpy as np
import fit_tools as FT, combined_model as W, combined_model_run as R


def main(univ, r):
    """Refine every fold of regime r for each configuration, skipping folds already refined."""
    FT.pin_to_cpus(); ds = R.reg_days(r); D = [W.Day(d, univ) for d in ds]
    for conf in ("g4", "g2", "one", "d4"):
        own, kind = R.CONF[conf]; pool = [np.load(R.sfile(univ, conf, r, f))["u"] for f in (0, 1, 2, 3, 4, 9)]
        if conf == "d4": pool += [np.load(R.sfile(univ, "g4", r, f)[:-4] + ".v2.npz")["u"] for f in (0, 9)]
        if conf == "g4": pool += [np.load(R.sfile(univ, "d4", r, f))["u"] for f in (0, 1, 2, 3, 4, 9)]
        for f in (0, 1, 2, 3, 4, 9):
            out = R.sfile(univ, conf, r, f)[:-4] + ".v2.npz"
            if os.path.exists(out): continue
            t = time.time(); sh = W.Shape([x for x, d in zip(D, ds) if f == 9 or R.fold(d) != f], kind=kind, own=own); z = np.load(R.sfile(univ, conf, r, f)); c = []
            best = (z["u"].ravel(), float(z["cost"])); e0 = [.5 * float((np.asarray(sh.resid(u.ravel())) ** 2).sum()) for u in pool]
            for k in np.argsort(e0)[:4]:                           # 100 iterations from the four best of the pool, then 600 more from the best
                th, cost, it, ok = FT.fit_lm(sh, pool[k].ravel(), max_iter=100, tol=1e-7, bounds=14.0); c.append(cost)
                if cost < best[1]: best = (th, cost)
            th, cost, it, ok = FT.fit_lm(sh, best[0], max_iter=600, tol=1e-7, bounds=14.0); c.append(cost); best = (th, cost) if cost < best[1] else best; pool.append(best[0].reshape(pool[0].shape))
            np.savez(out, u=best[0].reshape(W.Day(ds[0], univ).n, -1), cost=best[1], nres=sh.y.size, n=len(sh.Y)); print(r, f, conf, f"old {float(z['cost']):.0f} new {best[1]:.0f}; from each start", np.round(c), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]))
