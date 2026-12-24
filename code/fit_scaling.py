"""fit_scaling.py: fit L(C) = E + A * C^(-alpha) to small runs and extrapolate (Chapter 6.6).

    python fit_scaling.py runs.csv 1.26e19
runs.csv has a header and columns: compute_flops,val_loss  (one row per finished run).
Needs only numpy. For each alpha on a fine grid, E and A are a linear least-squares fit;
the alpha with the smallest error wins. Leave-one-out refits give the spread.
"""
import sys
import numpy as np

ALPHAS = np.linspace(0.005, 0.6, 1200)

def fit(C, L):
    best = None
    for a in ALPHAS:
        X = np.stack([np.ones_like(C), C ** -a], axis=1)
        (E, A), *_ = np.linalg.lstsq(X, L, rcond=None)
        if E < 0 or A <= 0:
            continue
        err = np.sum((X @ np.array([E, A]) - L) ** 2)
        if best is None or err < best[0]:
            best = (err, E, A, a)
    if best is None:
        raise ValueError("no fit with E >= 0 and A > 0; check the data")
    return best[1:]

def law(C, E, A, alpha):
    return E + A * C ** -alpha

if __name__ == "__main__":
    data = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1)
    C, L = data[:, 0], data[:, 1]
    E, A, alpha = fit(C, L)
    print(f"E = {E:.3f}  A = {A:.3g}  alpha = {alpha:.4f}")
    for c, l in zip(C, L):
        print(f"  C = {c:.2e}: measured {l:.4f}, fit {law(c, E, A, alpha):.4f}")
    if len(sys.argv) > 2:
        target = float(sys.argv[2])
        loo = [law(target, *fit(np.delete(C, i), np.delete(L, i))) for i in range(len(C))]
        print(f"predicted loss at C = {target:.2e}: {law(target, E, A, alpha):.3f} "
              f"(leave-one-out range {min(loo):.3f}-{max(loo):.3f})")
