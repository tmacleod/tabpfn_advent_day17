"""Fit a sliding-point model to each rink's practice shots. python sim/physics.py <set from gen.py>
'even': one friction + 2-D tilt. 'patchy': the same plus a smooth friction map (dev/test only).
Both get the true spread of the hidden ice as their prior."""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import get_context
from scipy.interpolate import RegularGridInterpolator
G = 9.81; PRIOR = np.array([.25, .006, .006])      # sd of log friction, tilt x, tilt y (the generator's own)
NOISE = .02                                        # metres; arm error plus model error for 'patchy'
c = np.load("data/calib.npz"); cmd, out = c["cmd"][0], c["out"][0]
A, P = np.unique(cmd[:, 0]), np.unique(cmd[:, 1])
LAUNCH = RegularGridInterpolator((A, P), out[:, 4:8].reshape(len(A), len(P), 4), bounds_error=False, fill_value=None)
# friction-map basis: bumps on a 15 cm grid with covariance of the generator's field (sd .35, 30 cm)
bx, by = np.meshgrid(np.arange(1.2, 2.95, .15), np.arange(.45, 1.1, .15), indexing="ij"); B = np.c_[bx.ravel(), by.ravel()]
def kern(a, b): return np.exp(-((a[..., None, :] - b) ** 2).sum(-1) / (2 * .30 ** 2))
Kc = np.linalg.cholesky(kern(B, B) + 1e-6 * np.eye(len(B))); W = .35 * np.linalg.inv(Kc).T    # field(x) = kern(x,B) W z, z~N(0,1)

def slide(th, L, patchy, dt=.01, T=500, law=False):
    """th: (k, 3[+m]) standardised parameters; L: (s,4) launches -> stops (k,s,2)"""
    k, s = len(th), len(L); mu0 = .05 * np.exp(PRIOR[0] * th[:, 0])[:, None]; t = (th[:, 1:3] * PRIOR[1:])[:, None] * G
    p = np.repeat(L[None, :, :2], k, 0).copy(); v = np.repeat(L[None, :, 2:], k, 0).copy(); live = np.ones((k, s), bool)
    w = (W @ th[:, 3:].T).T if patchy else None
    for _ in range(T):
        mu = mu0 * np.exp(np.einsum("ksb,kb->ks", kern(p, B), w)) if patchy else mu0
        sp = np.linalg.norm(v, axis=-1)
        if law: mu = mu * (np.maximum(sp, .05) / .5) ** -.5        # knows real curling friction
        dec = mu * G * dt
        live &= sp > dec                      # friction can stop it within this step
        if not live.any(): break
        a = -mu[..., None] * G * v / np.maximum(sp, 1e-9)[..., None] + t
        p += np.where(live[..., None], v * dt + .5 * a * dt * dt, 0); v = np.where(live[..., None], v + a * dt, 0)
    return p

def fit(L, Y, patchy, noise, iters=12, law=False):
    """MAP by Levenberg-Marquardt on standardised parameters (prior N(0,1))."""
    m = 3 + (len(B) if patchy else 0); z = np.zeros(m); lam = 1e-2; eps = 1e-3
    def cost(r, z): return (r ** 2).sum() / noise ** 2 + (z ** 2).sum()
    r = (slide(z[None], L, patchy, law=law)[0] - Y).ravel(); C = cost(r, z)
    for _ in range(iters):
        J = (slide(z + eps * np.eye(m), L, patchy, law=law).reshape(m, -1) - (r + Y.ravel())).T / eps
        H = J.T @ J / noise ** 2 + np.eye(m); g = J.T @ r / noise ** 2 + z
        for _ in range(6):
            zn = z - np.linalg.solve(H + lam * np.eye(m), g); rn = (slide(zn[None], L, patchy, law=law)[0] - Y).ravel(); Cn = cost(rn, zn)
            if Cn < C: break
            lam *= 5
        else: break
        done = C - Cn < 1e-4 * C; z, r, C, lam = zn, rn, Cn, lam / 5
        if done: break
    return z
def job(a):
    cmd, out, full = a; L = LAUNCH(cmd); res = {}
    for n in (5, 10):
        # the even-ice model's own misfit on patchy ice is ~4-10 cm: choose its noise level by evidence on practice residuals
        best = None
        for s in (.02, .04, .08):
            z = fit(L[:n], out[:n, :2], False, s); r = slide(z[None], L[:n], False)[0] - out[:n, :2]
            J = (slide(z + 1e-3 * np.eye(3), L[:n], False) - slide(z[None], L[:n], False)).reshape(3, -1).T / 1e-3
            ev = -(r ** 2).sum() / 2 / s ** 2 - 2 * n * np.log(s) - (z ** 2).sum() / 2 - .5 * np.linalg.slogdet(J.T @ J / s ** 2 + np.eye(3))[1]
            if best is None or ev > best[0]: best = (ev, z)
        z = best[1]; res["even%d" % n] = slide(z[None], L, False)[0]; res["par%d" % n] = z
        if full:
            z = fit(L[:n], out[:n, :2], True, NOISE); res["patchy%d" % n] = slide(z[None], L, True)[0]
            if full == "law":
                z = fit(L[:n], out[:n, :2], True, NOISE, law=True); res["expert%d" % n] = slide(z[None], L, True, law=True)[0]
    return res
if __name__ == "__main__":
    k = sys.argv[1]; d = np.load("data/%s.npz" % k); t = time.time(); full = "" if "early" in k else ("law" if k[0] == "p" else "yes")
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 14) as Q: R = Q.map(job, [(c, o, full) for c, o in zip(d["cmd"], d["out"])], chunksize=1)
    np.savez("data/phys_%s.npz" % k, **{q: np.array([r[q] for r in R]) for q in R[0]})
    Y = d["out"][:, 10:, :2]
    print(k, "%.0fs" % (time.time() - t), {q: float(np.median(np.linalg.norm(np.array([r[q] for r in R])[:, 10:] - Y, axis=-1)).__round__(4)) for q in R[0] if "par" not in q}, "(median error, m, on shots after practice)")
