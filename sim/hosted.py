"""Hosted TabPFN-4 on exactly the same rows as the local model. Quotes first and stops above MAX tokens.
TABPFN_TOKEN=... python sim/hosted.py {test|final} [--go]"""
import os, re, sys, time, json, numpy as np, pandas as pd
import tabpfn_client as tc
from tabpfn_client import TabPFNRegressor, config
from tabpfn_client.cost import estimate_cost
which, go = sys.argv[1], "--go" in sys.argv; MAX = 60_000; S = 10
tc.set_access_token(os.environ["TABPFN_TOKEN"])
def used(): return tuple(map(int, re.search(r"used (\d+) of the allowed limit of (\d+)", config.get_api_usage()).groups()))
def load(k): d = np.load("data/%s.npz" % k); return d["cmd"], d["out"][..., :2]
e = [load("early0"), load("early1")]; Ec, Eo = (np.concatenate([a[i] for a in e]) for i in (0, 1)); t_ = [load(k) for k in (["final%d" % i for i in range(5)] if which == "final" else [which])]; Tc, To = (np.concatenate([a[i] for a in t_]) for i in (0, 1)); R = len(Tc)
def rows(c, o, n, sel):
    k = c[:, sel].shape[1]; a = (c[:, sel] - np.array([0, .725])) / np.array([9., .17])
    return np.concatenate([a, np.repeat(o[:, None, :n].reshape(len(c), 1, -1), k, 1)], -1).reshape(len(c) * k, -1)
plan = {n: (rows(Ec, Eo, n, slice(n, None)), Eo[:, n:].reshape(-1, 2), rows(Tc, To, n, slice(S, None))) for n in (5, 10)}
q = sum(2 * estimate_cost(pd.DataFrame(X), pd.DataFrame(Q), model_version="v4", n_estimators=1).estimated_cost for X, _, Q in plan.values())
u, lim = used(); print("quote %d, used %d of %d" % (q, u, lim), flush=True); assert q <= MAX and u + q < lim - 1_000_000
if go:
    out = {}
    for n, (X, Y, Q) in plan.items():
        p = []
        for i in (0, 1):
            t = time.time(); m = TabPFNRegressor(model_path="v4_default", n_estimators=1, random_state=0); m.fit(X, Y[:, i]); p.append(m.predict(Q)); print(n, "xy"[i], "%.0fs" % (time.time() - t), flush=True)
            np.save("data/hosted_%s_%d_%s.npy" % (which, n, "xy"[i]), p[-1])
        out[str(n)] = np.stack(p, 1).reshape(R, -1, 2)
    np.savez("data/hosted_%s.npz" % which, **out); print("charged", used()[0] - u)
