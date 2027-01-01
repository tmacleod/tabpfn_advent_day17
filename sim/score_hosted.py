"""Score the saved TabPFN-4 predictions like every other model (fresh plain rinks)."""
import numpy as np
from models import *
E, T = sets("plain", "final"); To = T[1]; B = buttons(To, BSEED["plain"]["final"]); H = np.load("data/hosted_final.npz")
for n in (5, 10):
    p = H[str(n)]; k, m = play(p, To, B); e = np.median(np.linalg.norm(p - To[:, S:], axis=-1)); np.savez_compressed("results/plain_final_%d_tabpfn4.npz" % n, shot=k.astype(np.int16), miss=m.astype(np.float32), prederr=np.float32(e), buttons=B)
    print(n, "TabPFN-4 median %.2f cm, within 5 cm %.1f%%, prediction error %.2f cm; against local 3.5: %+.0f%% [%+.0f, %+.0f]" % (100*np.median(m), 100*(m < .05).mean(), 100*e, *versus(m, np.load("results/plain_final_%d_tabpfn35.npz" % n)["miss"])))
