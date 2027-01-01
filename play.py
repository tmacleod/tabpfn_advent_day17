"""Robot curling: practise, predict, throw.

    python play.py                          five practice stones on a new rink, then three buttons
    python play.py --rink 7 --change        someone swaps the ice half-way; the robot has to notice
    python play.py --record match.npz       also save every movement, for the film

TabPFN-3.5 runs on your own computer. It has seen 200 earlier rinks (context/earlier_rinks.npz), never this one."""
import argparse, os, sys, time, warnings
if sys.platform == "linux": os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
import numpy as np
from gen import GRID, PRACTICE
from rink import XML, CurlingEnv, Rink
N, ALARM = 5, None            # practice stones; alarm level comes from results/swap.json
HERE = os.path.dirname(os.path.abspath(__file__))
def scale(c): return (np.asarray(c, float) - [0, .725]) / [9., .17]


class Brain:
    """TabPFN reads: this shot, and where the five practice stones stopped on this rink. It answers: where will it stop?"""
    def __init__(self, device="auto"):
        from tabpfn import TabPFNRegressor
        d = np.load(os.path.join(HERE, "context", "earlier_rinks.npz")); c, o = d["shots"].astype(float), d["stops"].astype(float); k = c.shape[1] - N
        X = np.concatenate([scale(c[:, N:]), np.repeat(o[:, None, :N].reshape(len(c), 1, -1), k, 1)], -1).reshape(len(c) * k, -1); Y = o[:, N:].reshape(-1, 2)
        self.m = [TabPFNRegressor(device=device, random_state=0, ignore_pretraining_limits=True, fit_mode="fit_with_cache").fit(X, Y[:, i]) for i in (0, 1)]
    def look(self, practice):
        """Predict all 420 possible shots: where each would stop, and how sure it is."""
        Q = np.c_[scale(GRID), np.repeat(np.ravel(practice)[None], len(GRID), 0)]; P, V = [], []
        for m in self.m:
            d = m.predict(Q, output_type="full"); P.append(d["mean"]); V.append(d["criterion"].to(d["logits"].device).variance(d["logits"]).cpu().numpy())
        return np.stack(P, 1), np.sqrt(np.stack(V, 1))


class Robot:
    def __init__(self, seed, record=False):
        self.env = CurlingEnv(); self.noise = np.random.default_rng([seed, 99]); self.log = [] if record else None
    def throw(self, aim, power, rink, **note):
        """The arm adds its own error: 0.3 degrees, 1% power."""
        e = self.env; e.set_rink(rink); e.tape = [] if self.log is not None else None
        o = e.shot(aim + self.noise.normal(0, .3), min(power * (1 + self.noise.normal(0, .01)), 1.0)); stop = np.array([o["x"], o["y"]])
        if self.log is not None: self.log.append(dict(tape=np.array(e.tape, np.float32), aim=aim, power=power, stop=stop, **note))
        return stop


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("--rink", type=int, default=3); a.add_argument("--buttons", type=int, default=3); a.add_argument("--change", action="store_true"); a.add_argument("--record"); a.add_argument("--level", type=float); a = a.parse_args()
    import json
    level = a.level or (json.load(open(os.path.join(HERE, "results", "swap.json")))["levels"]["tabpfn35"] if os.path.exists(os.path.join(HERE, "results", "swap.json")) else 4.0)
    rinks = [Rink(70000 + a.rink), Rink(80000 + a.rink)]; bot = Robot(a.rink, bool(a.record)); g = np.random.default_rng([a.rink, 5]); t = time.time(); brain = Brain(); print("TabPFN has read 200 earlier rinks (%.0f s)" % (time.time() - t))
    ice = 0
    def practise():
        s = [bot.throw(*PRACTICE[i], rinks[ice], kind="practice", ice=ice) for i in range(N)]; print("  practice stones stopped at", " ".join("(%.2f, %.2f)" % tuple(x) for x in s)); return brain.look(s)
    P, V = practise()
    for k in range(2 * a.buttons if a.change else a.buttons):
        if a.change and k == a.buttons: ice = 1; print("  ... someone changes the ice. Nobody tells the robot.")
        while True:
            b = np.array([g.uniform(1.5, 2.1), g.uniform(.67, .83)]); d = np.linalg.norm(P - b, axis=1)
            if d.min() < .02: break
        i = int(d.argmin()); stop = bot.throw(*GRID[i], rinks[ice], kind="shot", ice=ice, button=b, pick=i, P=P, V=V); z = float(np.sqrt((((stop - P[i]) / V[i]) ** 2).sum()))
        print("button (%.2f, %.2f): aim %+.1f deg, power %.2f. Missed by %.1f cm%s" % (*b, *GRID[i], 100 * np.linalg.norm(stop - b), "  <- not where I expected (%.1f spreads off)" % z if z > level else ""))
        if z > level: print("  Something has changed. Five more practice stones, please."); P, V = practise()
    if a.record: np.savez_compressed(a.record, log=np.array(bot.log, object), fields=np.array([r.field for r in rinks]), tilts=np.array([r.tilt for r in rinks])); print("saved", a.record)
