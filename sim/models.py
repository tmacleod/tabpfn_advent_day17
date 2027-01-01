"""The learned models and the scoring, shared by every experiment."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
S = 10                                                # shots 0-9 are practice, 10+ are the 420 final candidates
AL = np.logspace(-4, 4, 17)
def load(*kinds):
    c, o, p = [], [], []
    for k in kinds:
        d = np.load("data/%s.npz" % k); c.append(d["cmd"]); o.append(d["out"][..., :2]); p.append(np.load("data/phys_%s.npz" % k))
    return np.concatenate(c), np.concatenate(o), {q: np.concatenate([x[q] for x in p]) for q in p[0].files}
def sets(ice, split):
    """(earlier rinks, rinks to play on)"""
    i = "p" if ice == "pebbled" else ""
    return load(i + "early0", i + "early1"), load(*([i + "dev"] if split == "dev" else [i + "final%d" % k for k in range(5)]))
def buttons(To, seed, n=10):
    g = np.random.default_rng(seed); B = np.zeros((len(To), n, 2))
    for r in range(len(To)):
        for b in range(n):
            while True:
                q = np.array([g.uniform(1.5, 2.1), g.uniform(.67, .83)])
                if np.linalg.norm(To[r, S:] - q, axis=1).min() < .03: break
            B[r, b] = q
    return B
BSEED = dict(plain=dict(dev=1, final=3), pebbled=dict(dev=4, final=5))
def act(c): return (c - np.array([0, .725])) / np.array([9., .17])
def rows(c, o, p, n, phys, sel):
    """One row per shot: the shot, where the rink's n practice stones stopped, and optionally the physics fit."""
    k = c[:, sel].shape[1]; f = [act(c[:, sel]), np.repeat(o[:, None, :n].reshape(len(c), 1, -1), k, 1)]
    if phys: f += [np.repeat(p["par%d" % n][:, None], k, 1), p["even%d" % n][:, sel]]
    return np.concatenate(f, -1).reshape(len(c) * k, -1)
def table(E, T, n, phys=False, rinks=None):
    """training rows, training stops, rink number of each row, rows to predict"""
    c, o, p = E; r = slice(0, rinks); c, o, p = c[r], o[r], {q: v[r] for q, v in p.items()}; sel = slice(n, None)
    return rows(c, o, p, n, phys, sel), o[:, sel].reshape(-1, 2), np.repeat(np.arange(len(c)), c.shape[1] - n), rows(*T, n, phys, slice(S, None))
def ridge(X, Y, G, Q, n):
    mu, sd = X[:, 2:2 + 2 * n].mean(0), X[:, 2:2 + 2 * n].std(0)
    def f(X):
        a = PolynomialFeatures(2, include_bias=False).fit_transform(X[:, :2]); z = np.c_[(X[:, 2:2 + 2 * n] - mu) / sd, X[:, 2 + 2 * n:]]
        return np.concatenate([a, z, (a[:, :, None] * z[:, None]).reshape(len(a), -1)], 1)
    m = make_pipeline(StandardScaler(), RidgeCV(AL, cv=list(GroupKFold(5).split(X, groups=G)))).fit(f(X), Y); return m.predict(f(Q)), m.predict(f(X))
def ridge_local(T, n):
    c, o, _ = T; P = PolynomialFeatures(2, include_bias=False); out = []
    for r in range(len(c)): out.append(make_pipeline(StandardScaler(), RidgeCV(AL)).fit(P.fit_transform(act(c[r, :n])), o[r, :n]).predict(P.transform(act(c[r, S:]))))
    return np.array(out)
def catboost(X, Y, Q, threads=16, **kw):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(loss_function="MultiRMSE", random_seed=0, thread_count=threads, allow_writing_files=False, verbose=0, **kw).fit(X, Y).predict(Q)
def tabpfn(X, Y, Q, truth=None, chunk=4000):
    """Local TabPFN-3.5, one fit for x and one for y. Returns mean, sd and, given the true stops, where each fell in the predicted range (0-1)."""
    import torch
    from tabpfn import TabPFNRegressor
    M, V, C = [], [], []
    for i in (0, 1):
        m = TabPFNRegressor(device="auto", random_state=0, ignore_pretraining_limits=True).fit(X, Y[:, i]); a, v, c = [], [], []
        for s in range(0, len(Q), chunk):
            d = m.predict(Q[s:s + chunk], output_type="full"); L, K = d["logits"], d["criterion"]; a.append(d["mean"]); v.append(K.to(L.device).variance(L).cpu().numpy())
            if truth is not None: c.append(K.cdf(L, torch.as_tensor(truth[s:s + chunk, i:i + 1], dtype=L.dtype, device=L.device)).cpu().numpy().ravel())
        M.append(np.concatenate(a)); V.append(np.concatenate(v)); C.append(np.concatenate(c) if c else np.zeros(len(Q)))
    return np.stack(M, 1), np.sqrt(np.stack(V, 1)), np.stack(C, 1)
def play(pred, To, B, sd=None):
    """Pick the shot predicted to stop nearest each button; with sd, the one with the smallest expected squared miss."""
    R = len(To); d = ((pred.reshape(R, -1, 2)[:, None] - B[:, :, None]) ** 2).sum(-1)
    if sd is not None: d = d + (sd.reshape(R, -1, 2) ** 2).sum(-1)[:, None]
    k = d.argmin(-1); return k, np.linalg.norm(To[:, S:][np.arange(R)[:, None], k] - B, axis=-1)
def versus(a, b, n=4000):
    """Median miss of a relative to b, with a 95% interval from resampling rinks."""
    i = np.random.default_rng(0).integers(0, len(a), (n, len(a))); q = np.median(a[i].reshape(n, -1), 1) / np.median(b[i].reshape(n, -1), 1) - 1
    return 100 * (np.median(a) / np.median(b) - 1), *(100 * np.percentile(q, [2.5, 97.5]))
