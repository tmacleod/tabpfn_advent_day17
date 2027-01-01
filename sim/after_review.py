"""Checks asked for by the two outside reviewers, run after the main results (Jan 1, 2027).  python sim/after_review.py {targets|redraws|cat}"""
import sys, json, numpy as np
from models import *
what = sys.argv[1]
if what == "targets":        # choose the buttons without looking at the throws that are scored: reachable according to separate, wobble-free throws
    E, T = sets("plain", "final"); To = T[1]; clean = np.concatenate([np.load("data/clean_final%d.npy" % i) for i in range(5)]); fake = To.copy(); fake[:, S:] = clean; B = buttons(fake, 21)
    r = {}
    for nm, p in [(k, np.load("data/pred/plain_final_5_%s.npz" % k)["p"]) for k in ("tabpfn35", "ridge_b", "ridge_c")] + [("tabpfn4", np.load("data/hosted_final.npz")["5"]), ("physics_even", T[2]["even5"][:, S:]), ("physics_patchy", T[2]["patchy5"][:, S:])]:
        m = play(p, To, B)[1]; r[nm] = [round(100 * float(np.median(m)), 2), round(100 * float((m < .05).mean()), 1)]; print(nm, "median %.2f cm, within 5 cm %.1f%%" % tuple(r[nm]))
    json.dump(r, open("results/review_targets.json", "w"), indent=1)
if what == "redraws":
    L = np.load("video/build/match.npz", allow_pickle=True)["log"]; g = np.random.default_rng([3, 5]); n = []
    for x in [x for x in L if x["kind"] == "shot"]:
        k = 0
        while True:
            b = np.array([g.uniform(1.5, 2.1), g.uniform(.67, .83)])
            if np.linalg.norm(x["P"] - b, axis=1).min() < .02: break
            k += 1
        assert np.allclose(b, x["button"]); n.append(k)
    print("buttons redrawn before each filmed shot:", n)
if what == "cat":            # one CatBoost for x and one for y, each with its own settings-free RMSE loss, same seven settings, tuned on the development rinks at every size
    from catboost import CatBoostRegressor
    from concurrent.futures import ThreadPoolExecutor
    E, T = sets("plain", "final"); B = buttons(T[1], BSEED["plain"]["final"]); D = sets("plain", "dev")[1]; DB = buttons(D[1], BSEED["plain"]["dev"]); n = int(sys.argv[2]); r = {}
    GR = [dict(iterations=i, learning_rate=l, depth=d) for i, l, d in ((1000, .1, 6), (3000, .03, 6), (3000, .03, 4), (2000, .03, 8), (300, .1, 4), (500, .03, 6), (1000, .03, 3))]
    for k in map(int, sys.argv[3:]):
        X, Y, G, Q = table(E, T, n, False, k); Qd = table(E, D, n, False, k)[3]; best = None
        for kw in GR:
            m = [CatBoostRegressor(loss_function="RMSE", random_seed=0, thread_count=12, allow_writing_files=False, verbose=0, **kw).fit(X, Y[:, i]) for i in (0, 1)]; d = np.median(play(np.stack([q.predict(Qd) for q in m], 1), D[1], DB)[1])
            if best is None or d < best[0]: best = (d, kw, m)
        m = play(np.stack([q.predict(Q) for q in best[2]], 1), T[1], B)[1]; np.savez_compressed("results/review_catsep_%d_%d.npz" % (n, k), miss=m.astype(np.float32)); print(n, "stones,", k, "rinks: separate CatBoosts median %.2f cm, within 5 cm %.1f%%" % (100*np.median(m), 100*(m < .05).mean()), best[1], flush=True)
