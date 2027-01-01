"""Simulate shots. python sim/gen.py {calib|dev|test|early0|early1}  ->  data/<name>.npz"""
import os, sys, time
if sys.platform == "linux": os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, warnings; warnings.filterwarnings("ignore")
from multiprocessing import get_context
from rink import CurlingEnv, Rink
ANG, POW = (-15., 15.), (.45, 1.)
PRACTICE = np.array([[0, .75], [-9, .95], [9, .95], [-9, .6], [9, .6], [0, 1.], [-14, .8], [14, .8], [4, .88], [-4, .68]], float)
GRID = np.array([[a, p] for a in np.linspace(*ANG, 21) for p in np.linspace(*POW, 20)])
CAL = np.array([[a, p] for a in np.linspace(*ANG, 11) for p in np.linspace(*POW, 23)])
SEED0 = dict(early0=1000, early1=1100, dev=5000, test=9000, **{"final%d" % i: 20000 + 20 * i for i in range(5)},
             pearly0=31000, pearly1=31100, pdev=35000, **{"pfinal%d" % i: 40000 + 20 * i for i in range(5)})   # p...: pebbled ice
_e = None
def job(j):
    global _e
    if _e is None: _e = CurlingEnv()
    kind, seed, part, nparts = j
    if kind == "calib":
        r = Rink(0, patch=0); r.field[:] = .05; r.tilt = np.zeros(2); cmd = CAL; noise = np.zeros_like(cmd)
    else:
        r = Rink(seed, pebbled=kind[0] == "p"); g = np.random.default_rng([seed, 7])
        cmd = np.r_[PRACTICE, GRID] if "early" not in kind else np.r_[PRACTICE, np.c_[g.uniform(*ANG, 30), g.uniform(*POW, 30)]]
        noise = np.c_[g.normal(0, .3, len(cmd)), g.normal(0, .01, len(cmd))]
    _e.set_rink(r); idx = np.arange(len(cmd))[part::nparts]; out = []
    for i in idx:
        o = _e.shot(cmd[i, 0] + noise[i, 0], min(cmd[i, 1] * (1 + noise[i, 1]), 1.0))
        out.append([o["x"], o["y"], o["z"], o["still"], *o["launch"]])
    return seed, idx, cmd[idx], np.array(out)
if __name__ == "__main__":
    k = sys.argv[1]; t = time.time(); W = 26
    seeds = [0] if k == "calib" else [SEED0[k] + i for i in range(100 if "early" in k else 20)]
    np_ = W if k == "calib" else (1 if "early" in k else 14)
    jobs = [(k, s, q, np_) for s in seeds for q in range(np_)]
    with get_context("spawn").Pool(W) as P: R = P.map(job, jobs, chunksize=1)
    n = max(i.max() for _, i, _, _ in R) + 1; C = np.zeros((len(seeds), n, 2)); O = np.zeros((len(seeds), n, 8))
    for s, i, c, o in R: C[seeds.index(s), i] = c; O[seeds.index(s), i] = o
    os.makedirs("data", exist_ok=True); np.savez("data/%s.npz" % k, seeds=seeds, cmd=C, out=O)
    bad = (O[..., 3] < 1) | (O[..., 2] < .40)
    print(k, O.shape, "%.0fs" % (time.time() - t), "not at rest / fell off:", int(bad.sum()), "x", O[..., 0].min().round(2), O[..., 0].max().round(2), "y", O[..., 1].min().round(2), O[..., 1].max().round(2))
