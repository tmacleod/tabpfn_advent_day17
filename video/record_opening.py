"""The opening throw: the robot aims with practice stones from a different rink, so it has never met this ice."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from play import *
M = np.load("video/build/match.npz", allow_pickle=True); L = M["log"]; other = [x["stop"] for x in L if x["kind"] == "practice" and x["ice"] == 1]
b = np.array([1.90, .77]); P, V = Brain().look(other[:5]); i = int(np.linalg.norm(P - b, axis=1).argmin()); bot = Robot(1003, True); s = bot.throw(*GRID[i], Rink(70003), kind="opening", ice=0, button=b, pick=i, P=P, V=V)
print("opening throw misses by %.0f cm, stops at" % (100 * np.linalg.norm(s - b)), s.round(2)); np.savez_compressed("video/build/opening.npz", log=np.array(bot.log, object))
