"""How close could anyone get? A predictor that knows each fresh rink exactly, but not the arm's random wobble.
python sim/floor.py {0..4} (40 s each), then python sim/floor.py score"""
import os, sys, time; os.environ.setdefault("MUJOCO_GL", "egl"); os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, warnings; warnings.filterwarnings("ignore")
from multiprocessing import get_context
import gen
def job(a):
    s, q = a
    if gen._e is None: gen._e = gen.CurlingEnv()
    gen._e.set_rink(gen.Rink(s)); return s, q, [[o["x"], o["y"]] for o in (gen._e.shot(*c) for c in gen.GRID[q::14])]
if __name__ == "__main__":
    if sys.argv[1] == "score":
        from models import *
        E, T = sets("plain", "final"); B = buttons(T[1], BSEED["plain"]["final"]); p = np.concatenate([np.load("data/clean_final%d.npy" % i) for i in range(5)]); k, m = play(p, T[1], B)
        for n in (5, 10): np.savez_compressed("results/plain_final_%d_perfect.npz" % n, shot=k.astype(np.int16), miss=m.astype(np.float32), buttons=B)
        print("perfect knowledge of the ice: median %.2f cm, within 5 cm %.1f%%" % (100*np.median(m), 100*(m < .05).mean())); sys.exit()
    t = time.time(); seeds = list(np.load("data/final%s.npz" % sys.argv[1])["seeds"]); P = np.zeros((20, 420, 2))
    with get_context("spawn").Pool(26) as Q:
        for s, q, o in Q.map(job, [(s, q) for s in seeds for q in range(14)], chunksize=1): P[seeds.index(s), q::14] = o
    np.save("data/clean_final%s.npy" % sys.argv[1], P); print("rinks", sys.argv[1], "%.0fs" % (time.time() - t))
