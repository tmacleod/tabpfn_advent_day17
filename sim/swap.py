"""The ice changes mid-match and nobody tells the robot. python sim/swap.py   (needs fit.py ... 5 {ridge,tab} on dev and final)"""
import json, numpy as np
from models import *
_E, _D = sets("plain", "dev"); _p = np.load("data/pred/plain_dev_5_tabpfn35.npz")["p"]; FIX = (_p - _D[1][:, S:].reshape(-1, 2)).std(0)      # measured on the development rinks
def setup(split):
    E, T = sets("plain", split); To = T[1]; R = len(To); out = {}
    for nm in ("tabpfn35", "ridge_b"):
        d = np.load("data/pred/plain_%s_5_%s.npz" % (split, nm)); p = d["p"].reshape(R, -1, 2); out[nm] = p, np.broadcast_to(d["sd"].reshape(R, -1, 2) if d["sd"].ndim == 2 else d["sd"], p.shape)
    p = out["tabpfn35"][0]; out["tabpfn35_fixed"] = p, np.broadcast_to(FIX, p.shape)          # TabPFN's stops with one fixed range for every shot, to see what its own ranges add
    return To, out
def match(To, P, sd, B, first, second, swap, level, shots=10):
    """One match. level: alarm when a stone lands this many predicted spreads off (None: never re-practise). Returns misses, alarm shots, shots played with up-to-date practice."""
    know = first; miss, alarms, fresh = [], [], []
    for k in range(shots):
        ice = second if k >= swap else first; b = B[ice, k]
        c = ((P[know] - b) ** 2).sum(-1).argmin(); stop = To[ice, S + c]; miss.append(np.linalg.norm(stop - b)); fresh.append(know == ice)
        if level is not None and np.sqrt((((stop - P[know, c]) / sd[know, c]) ** 2).sum()) > level: alarms.append(k); know = ice     # five new practice shots on the ice as it is now
    return np.array(miss), alarms, np.array(fresh)
res = {}
To, M = setup("dev"); R = len(To); BB = buttons(To, 11, 200).reshape(R, 20, 10, 2); levels = {}
for nm, (p, s) in M.items():
    g = np.arange(2, 12, .05); fa = np.array([np.mean([len(match(To, p, s, BB[:, j], r, r, 99, l)[1]) > 0 for r in range(R) for j in range(20)]) for l in g]); assert (fa <= .10).any(); levels[nm] = float(g[np.argmax(fa <= .10)])
    print("alarm level", nm, levels[nm], "-> false alarms on development matches %.1f%%" % (100 * fa[np.argmax(fa <= .10)]))
To, M = setup("final"); R = len(To); B = buttons(To, 12); g = np.random.default_rng(13); sw = g.integers(3, 7, R); other = (np.arange(R) + 37) % R
for nm, (p, s) in M.items():
    for lv in (levels[nm], None):
        A = [match(To, p, s, B, r, r, 99, lv) for r in range(R)]; C = [match(To, p, s, B, r, other[r], sw[r], lv) for r in range(R)]
        before = np.concatenate([c[0][:sw[r]] for r, c in enumerate(C)]); after = np.concatenate([c[0][sw[r] + 2:] for r, c in enumerate(C)]); ready = np.concatenate([c[0][sw[r]:][c[2][sw[r]:]] for r, c in enumerate(C)])
        first2 = np.concatenate([c[0][sw[r]:sw[r] + 1] for r, c in enumerate(C)])
        by = np.full((R, 9), np.nan)                 # misses from 3 shots before the swap to 5 after
        for r, c in enumerate(C):
            for j in range(9):
                if 0 <= sw[r] - 3 + j < 10: by[r, j] = c[0][sw[r] - 3 + j]
        np.save("results/swap_%s%s.npy" % (nm, "" if lv else "_never"), by.astype(np.float32))
        o = dict(noticed_within_2=np.mean([any(sw[r] <= k < sw[r] + 2 for k in c[1]) for r, c in enumerate(C)]), noticed_ever=np.mean([any(k >= sw[r] for k in c[1]) for r, c in enumerate(C)]), false_alarm=np.mean([len(a[1]) > 0 for a in A]),
                 median_before=100*np.median(before), first_shot_on_new_ice=100*np.median(first2), from_third_shot_on=100*np.median(after), after_repractice=100*np.median(ready) if len(ready) else None)
        res[nm + ("" if lv else "_never")] = o = {k: None if v is None else round(float(v), 3) for k, v in o.items()}; print(nm, "alarm %.2f" % lv if lv else "never re-practises", o)
json.dump(dict(levels=levels, results=res), open("results/swap.json", "w"), indent=1)
