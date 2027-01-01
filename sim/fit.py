"""Fit and play. python sim/fit.py {plain|pebbled} {dev|final} {5|10} {ridge|cat|tab|phys} -> results/<ice>_<split>_<n>_<model>.npz (chosen shot, miss)"""
import sys, time, json, os, numpy as np
from models import *
ice, split, n, what = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; t = time.time(); os.makedirs("results", exist_ok=True); os.makedirs("data/pred", exist_ok=True)
E, T = sets(ice, split); To = T[1]; R = len(To); B = buttons(To, BSEED[ice][split]); Yt = To[:, S:].reshape(-1, 2)
def done(name, p, **extra):
    k, m = play(p, To, B); e = np.linalg.norm(p.reshape(-1, 2) - Yt, axis=1)
    np.savez_compressed("results/%s_%s_%d_%s.npz" % (ice, split, n, name), shot=k.astype(np.int16), miss=m.astype(np.float32), prederr=np.float32(np.median(e)), buttons=B, **extra)
    print("%-8s %-5s %2d %-14s median %.2f cm  within 5 cm %.1f%%  prediction error %.2f cm  %.0fs" % (ice, split, n, name, 100*np.median(m), 100*(m < .05).mean(), 100*np.median(e), time.time()-t), flush=True)
if what == "phys":
    for k in ("even", "patchy", "expert"):
        if k + str(n) in T[2]: done("physics_" + k, T[2][k + str(n)][:, S:])
    c = act(T[0][0]); near = np.linalg.norm(c[:n, None] - c[S:], axis=-1).argmin(-1); d = np.linalg.norm(To[:, None, :n] - B[:, :, None], axis=-1).argmin(-1)
    for nm, k in (("nearest", near[d]), ("best_possible", np.linalg.norm(To[:, None, S:] - B[:, :, None], axis=-1).argmin(-1))):
        m = np.linalg.norm(To[:, S:][np.arange(R)[:, None], k] - B, axis=-1); np.savez_compressed("results/%s_%s_%d_%s.npz" % (ice, split, n, nm), shot=k.astype(np.int16), miss=m.astype(np.float32), buttons=B); print(ice, split, n, nm, "median %.2f cm" % (100*np.median(m)))
if what == "ridge":
    done("ridge_a", ridge_local(T, n))
    for ph in (False, True):
        X, Y, G, Q = table(E, T, n, ph); p, tr = ridge(X, Y, G, Q, n); done("ridge_" + "bc"[ph], p); np.savez("data/pred/%s_%s_%d_ridge_%s.npz" % (ice, split, n, "bc"[ph]), p=p, sd=(tr - Y).std(0))
if what == "cat":
    kw = json.load(open("catboost_settings.json"))
    for ph in (False, True): X, Y, G, Q = table(E, T, n, ph); done("catboost_" + "bc"[ph], catboost(X, Y, Q, threads=14, **kw["bc"[ph]]))
if what == "tab":
    X, Y, G, Q = table(E, T, n); p, s, c = tabpfn(X, Y, Q, Yt); done("tabpfn35", p, inside80=(np.abs(c - .5) < .4).mean(0)); np.savez("data/pred/%s_%s_%d_tabpfn35.npz" % (ice, split, n), p=p, sd=s, cdf=c)
