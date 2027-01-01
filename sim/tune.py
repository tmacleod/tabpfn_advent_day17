"""Settings chosen on the 20 development rinks, plain ice. python sim/tune.py {cat|tab}"""
import sys, time, numpy as np
from models import *
E, T = sets("plain", "dev"); To = T[1]; B = buttons(To, BSEED["plain"]["dev"]); t = time.time()
if sys.argv[1] == "cat":
    for ph in (False, True):
        X, Y, G, Q = table(E, T, 5, ph)
        for kw in (dict(iterations=1000, learning_rate=.1, depth=6), dict(iterations=3000, learning_rate=.03, depth=6), dict(iterations=3000, learning_rate=.03, depth=4), dict(iterations=2000, learning_rate=.03, depth=8)):
            p = catboost(X, Y, Q, threads=14, **kw); m = play(p, To, B)[1]
            print("physics" if ph else "same info", kw, "median %.2f cm, mean %.2f, pred error %.2f, %.0fs" % (100*np.median(m), 100*m.mean(), 100*np.median(np.linalg.norm(p.reshape(To[:, S:].shape)-To[:, S:], axis=-1)), time.time()-t), flush=True)
else:
    for n in (5, 10):
        X, Y, G, Q = table(E, T, n); p, s, c = tabpfn(X, Y, Q, To[:, S:].reshape(-1, 2))
        for nm, q in (("mean only", None), ("with spread", s)): m = play(p, To, B, q)[1]; print(n, nm, "median %.2f cm, mean %.2f, within 5 cm %.1f%%" % (100*np.median(m), 100*m.mean(), 100*(m < .05).mean()), "%.0fs" % (time.time()-t), flush=True)
        print("  true stops inside the central 50/80/95%% range: x %s y %s" % tuple(np.round([(np.abs(c[:, i]-.5) < w/2).mean() for w in (.5, .8, .95)], 2) for i in (0, 1)))
