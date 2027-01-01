"""The opening throw: the robot aims with practice stones from a different rink, so it has never met this ice."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from play import *
bot = Robot(1003, True); away = Robot(3); [away.throw(*PRACTICE[i], Rink(70003)) for i in range(N)]; [away.noise.normal(0, 1) for _ in range(8)]
b = np.array([1.90, .77]); P, V = Brain().look([away.throw(*PRACTICE[i], Rink(80003)) for i in range(N)]); i = int(np.linalg.norm(P - b, axis=1).argmin()); s = bot.throw(*GRID[i], Rink(70003), kind="opening", ice=0, button=b, pick=i, P=P, V=V)
print("opening throw misses by %.0f cm, stops at" % (100 * np.linalg.norm(s - b)), s.round(2)); np.savez_compressed("video/build/opening.npz", log=np.array(bot.log, object))
