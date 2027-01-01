"""How many earlier rinks? CatBoost is tuned again at every size, on the development rinks. python sim/curve.py {cheap|tab} rinks...  (plain ice, 5 practice shots, the 100 final rinks)"""
import sys, json, time, numpy as np
from models import *
E, T = sets("plain", "final"); To = T[1]; B = buttons(To, BSEED["plain"]["final"]); t = time.time()
def done(nm, k, p): m = play(p, To, B)[1]; np.savez_compressed("results/curve_%s_%d.npz" % (nm, k), miss=m.astype(np.float32)); print(k, "rinks", nm, "median %.2f cm, within 5 cm %.1f%%, %.0fs" % (100*np.median(m), 100*(m < .05).mean(), time.time()-t), flush=True)
D = sets("plain", "dev")[1]; DB = buttons(D[1], BSEED["plain"]["dev"])
GRIDS = [dict(iterations=i, learning_rate=l, depth=d) for i, l, d in ((1000, .1, 6), (3000, .03, 6), (3000, .03, 4), (2000, .03, 8), (300, .1, 4), (500, .03, 6), (1000, .03, 3))]
for k in map(int, sys.argv[2:]):
    X, Y, G, Q = table(E, T, 5, False, k)
    if sys.argv[1] == "tab": done("tabpfn35", k, tabpfn(X, Y, Q)[0])
    else:
        done("ridge_b", k, ridge(X, Y, G, Q, 5)[0]); Qd = table(E, D, 5, False, k)[3]; best = min(GRIDS, key=lambda kw: np.median(play(catboost(X, Y, Qd, threads=14, **kw), D[1], DB)[1])); print(k, "CatBoost settings", best)
        done("catboost_b", k, catboost(X, Y, Q, threads=14, **best))
        X, Y, G, Q = table(E, T, 5, True, k); done("ridge_c", k, ridge(X, Y, G, Q, 5)[0])
