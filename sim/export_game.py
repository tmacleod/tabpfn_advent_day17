"""Packs the robot's side of the browser game: python sim/export_game.py  ->  docs/play/rinks.js
Nothing is made up for the game. For each of the 100 unseen rinks: the hidden ice, where the simulated arm's stones really stopped (five practice stones and all
420 possible shots, wobble included), and where TabPFN-3.5 said they would stop after reading the five practice stones, with its spread."""
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import GRID, PRACTICE
from rink import GX, GY, Rink
mm = lambda a: np.round(np.asarray(a) * 1000).astype("<i2").tobytes(); b64 = lambda b: base64.b64encode(b).decode()
P = np.load("data/pred/plain_final_5_tabpfn35.npz"); p, sd = (P[k].reshape(100, 420, 2) for k in ("p", "sd")); d = [np.load("data/final%d.npz" % i) for i in range(5)]; seeds = np.concatenate([x["seeds"] for x in d]); out = np.concatenate([x["out"][..., :2] for x in d]); ice = []
for k, s in enumerate(seeds):
    R = Rink(int(s)); ice.append(dict(tilt=[round(float(t), 6) for t in R.tilt], mu=b64(np.round(R.field * 1e5).astype("<u2").tobytes()), practice=b64(mm(out[k, :5])), stops=b64(mm(out[k, 10:])), guess=b64(mm(p[k])), spread=b64(np.clip(np.round(sd[k] * 1000), 1, 65535).astype("<u2").tobytes())))
c = np.load("data/calib.npz"); A, W = np.unique(c["cmd"][0][:, 0]), np.unique(c["cmd"][0][:, 1])
js = dict(gx=[float(GX[0]), float(GX[-1]), len(GX)], gy=[float(GY[0]), float(GY[-1]), len(GY)], aims=A.round(4).tolist(), powers=W.round(4).tolist(), launch=c["out"][0][:, 4:8].round(4).ravel().tolist(), grid=GRID.round(4).ravel().tolist(), drills=PRACTICE[:5].tolist(), rinks=ice)
open("docs/play/rinks.js", "w").write("const DATA = " + json.dumps(js, separators=(",", ":")) + ";\n"); print("%.0f KB" % (os.path.getsize("docs/play/rinks.js") / 1024), "largest spread %.2f m" % sd.max())
