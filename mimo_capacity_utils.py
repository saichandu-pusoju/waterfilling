import numpy as np

def water_filling(eigvals, P_total, tol=1e-9):
    lam = np.asarray(eigvals, dtype=float).copy()
    if lam.ndim != 1:
        lam = lam.ravel()
    order = np.argsort(lam)[::-1]
    lam_sorted = lam[order]
    active = lam_sorted > tol
    P_sorted = np.zeros_like(lam_sorted)

    while True:
        lam_act = lam_sorted[active]
        if lam_act.size == 0 or P_total <= 0:
            break
        mu = (P_total + np.sum(1.0 / lam_act)) / lam_act.size
        P_act = mu - 1.0 / lam_act
        neg = P_act <= 0
        if np.any(neg):
            act_idx = np.where(active)[0]
            active[act_idx[neg]] = False
            continue
        P_sorted[active] = P_act
        break

    P_sorted[P_sorted < 0] = 0.0
    P_alloc = np.zeros_like(P_sorted)
    P_alloc[order] = P_sorted
    return P_alloc

def opt_capacity(H, snr_linear):
    lam = (np.linalg.svd(H, compute_uv=False))**2
    P_alloc = water_filling(lam, float(snr_linear))
    return float(np.sum(np.log2(1.0 + P_alloc * lam)))

def eq_capacity(H, snr_linear):
    lam = (np.linalg.svd(H, compute_uv=False))**2
    n = lam.size if lam.size > 0 else 1
    P_eq = float(snr_linear) / n
    return float(np.sum(np.log2(1.0 + P_eq * lam)))
