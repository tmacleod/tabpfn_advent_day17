"""python sim/evaluate.py {dev|test}: every model picks a shot for every button; misses come from the simulator."""
import sys, time, json, numpy as np, torch, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from tabpfn import TabPFNRegressor
which = sys.argv[1]; t0 = time.time()
def load(k):
    d = np.load("data/%s.npz" % k); p = np.load("data/phys_%s.npz" % k); return d["cmd"], d["out"][..., :2], {q: p[q] for q in p.files}
e0, e1 = load("early0"), load("early1")
Ec, Eo = np.r_[e0[0], e1[0]], np.r_[e0[1], e1[1]]; Ep = {q: np.r_[e0[2][q], e1[2][q]] for q in e0[2]}
Tc, To, Tp = load(which); R = len(Tc); S = 10                     # shots 0-9 practice, 10: final candidates
CZ = np.array([0, .725]), np.array([9., .17])
def act(c): return (c - CZ[0]) / CZ[1]
# buttons
g = np.random.default_rng(1 if which == "dev" else 2); BTN = np.zeros((R, 10, 2))
for r in range(R):
    for b in range(10):
        while True:
            q = np.array([g.uniform(1.5, 2.1), g.uniform(.67, .83)])
            if np.linalg.norm(To[r, S:] - q, axis=1).min() < .03: break
        BTN[r, b] = q
def rows(c, o, p, n, phys, sel):
    """one row per shot: the shot, the rink's n practice stops, and optionally the physics fit"""
    k = c[:, sel].shape[1]; f = [act(c[:, sel]), np.repeat(o[:, None, :n].reshape(len(c), 1, -1), k, 1)]
    if phys: f += [np.repeat(p["par%d" % n][:, None], k, 1), p["even%d" % n][:, sel]]
    return np.concatenate(f, -1).reshape(len(c) * k, -1)
def ridge_x(X, n, phys):
    a = PolynomialFeatures(2, include_bias=False).fit_transform(X[:, :2]); z = (X[:, 2:2 + 2 * n] - MU[:2 * n]) / SD[:2 * n]
    f = [a, z, (a[:, :, None] * z[:, None]).reshape(len(a), -1)]
    if phys:
        q = X[:, 2 + 2 * n:]; f += [q, (a[:, :, None] * q[:, None]).reshape(len(a), -1)]
    return np.concatenate(f, 1)
MU, SD = Eo[:, :S].reshape(len(Eo), -1).mean(0), Eo[:, :S].reshape(len(Eo), -1).std(0)
AL = np.logspace(-4, 4, 17)
def tab(): return TabPFNRegressor(device="cuda", random_state=0, ignore_pretraining_limits=True)
def tabfit(X, y, Q):
    out = []
    for i in (0, 1):
        m = tab(); m.fit(X, y[:, i]); out.append(np.concatenate([m.predict(q) for q in np.array_split(Q, max(1, len(Q) // 5000))]))
    return np.stack(out, 1)
pred = {}
for n in (5, 10):
    # earlier rinks: train on shots the n-shot practice has not already shown
    sel = slice(n, None); G = np.repeat(np.arange(len(Ec)), Ec.shape[1] - n); Y = Eo[:, sel].reshape(-1, 2); fin = slice(S, None)
    for tag, ph in (("b", False), ("c", True)):
        X, Q = rows(Ec, Eo, Ep, n, ph, sel), rows(Tc, To, Tp, n, ph, fin)
        m = make_pipeline(StandardScaler(), RidgeCV(AL, cv=list(GroupKFold(5).split(X, groups=G)))); m.fit(ridge_x(X, n, ph), Y)
        pred["ridge_" + tag, n] = m.predict(ridge_x(Q, n, ph)).reshape(R, -1, 2)
        pred["tabpfn_" + tag, n] = tabfit(X, Y, Q).reshape(R, -1, 2)
    P2 = PolynomialFeatures(2, include_bias=False)
    ra, ta = [], []
    for r in range(R):
        X, Q = act(Tc[r, :n]), act(Tc[r, S:]); m = make_pipeline(StandardScaler(), RidgeCV(AL)); m.fit(P2.fit_transform(X), To[r, :n]); ra.append(m.predict(P2.transform(Q)))
        ta.append(tabfit(X, To[r, :n], Q))
    pred["ridge_a", n], pred["tabpfn_a", n] = np.array(ra), np.array(ta)
    pred["physics_even", n] = Tp["even%d" % n][:, S:]; pred["physics_patchy", n] = Tp["patchy%d" % n][:, S:]
    print("n", n, "models done %.0fs" % (time.time() - t0), flush=True)
miss, perr = {}, {}
ix = np.arange(R)[:, None]
for (k, n), p in pred.items():
    pick = np.linalg.norm(p[:, None] - BTN[:, :, None], axis=-1).argmin(-1); miss[k, n] = np.linalg.norm(To[:, S:][ix, pick] - BTN, axis=-1)
    perr[k, n] = float(np.median(np.linalg.norm(p - To[:, S:], axis=-1)))
for n in (5, 10):
    d = np.linalg.norm(To[:, None, :n] - BTN[:, :, None], axis=-1).argmin(-1)        # repeat the practice shot that came closest
    w = act(Tc[:, S:])[0]; near = np.linalg.norm(act(Tc[0, :n])[:, None] - w, axis=-1).argmin(-1)
    miss["nearest_practice", n] = np.linalg.norm(To[:, S:][ix, near[d]] - BTN, axis=-1)
    miss["best_possible", n] = np.linalg.norm(To[:, None, S:] - BTN[:, :, None], axis=-1).min(-1)
np.savez("data/miss_%s.npz" % which, **{"%s|%d" % k: v for k, v in miss.items()})
bs = np.random.default_rng(0).integers(0, R, (4000, R))
print("\n%-18s %s" % (which.upper(), "median miss cm (pred. error cm)   5 shots | 10 shots"))
for k in dict.fromkeys(k for k, _ in miss): print("%-18s" % k, "  |  ".join("%5.1f (%s)" % (100 * np.median(miss[k, n]), "%.1f" % (100 * perr[k, n]) if (k, n) in perr else "-") for n in (5, 10)))
print("\nTabPFN median miss relative to each rival (95% interval over rinks); gate needs -20% or better")
for v in ("tabpfn_a", "tabpfn_b", "tabpfn_c"):
    for k in ("ridge_a", "ridge_b", "ridge_c", "physics_even", "physics_patchy"):
        s = []
        for n in (5, 10):
            a, b = miss[v, n], miss[k, n]; q = np.median(a[bs].reshape(4000, -1), 1) / np.median(b[bs].reshape(4000, -1), 1) - 1
            s.append("%+4.0f%% [%+.0f, %+.0f]" % (100 * (np.median(a) / np.median(b) - 1), *(100 * np.percentile(q, [2.5, 97.5]))))
        print("%-9s vs %-15s" % (v, k), "   ".join(s))
print("total %.0fs, GPU peak %.1f GB" % (time.time() - t0, torch.cuda.max_memory_allocated() / 1e9))
