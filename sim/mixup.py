"""The wrong rink's practice stones. python sim/mixup.py"""
import json, numpy as np
from models import *
E, T = sets("plain", "final"); To = T[1]; R = len(To); B = buttons(To, BSEED["plain"]["final"]); out = {}
for n in (5, 10):
    p = np.load("data/pred/plain_final_%d_tabpfn35.npz" % n)["p"].reshape(R, -1, 2); a = play(p[(np.arange(R) + 37) % R], To, B)[1]; b = play(p, To, B)[1]; v = versus(a, b)
    out[n] = dict(own=100*float(np.median(b)), other=100*float(np.median(a)), change=[round(float(x)) for x in v], own5=float((b < .05).mean()), other5=float((a < .05).mean())); print(n, out[n])
json.dump(out, open("results/mixup.json", "w"), indent=1)
