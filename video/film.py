"""The film, drawn one exact 1/60 s at a time from the recorded match.
python video/film.py CLIPS.npz OUT.mp4 [--workers 8] [--still SECONDS,SECONDS,... OUT.png]
Needs play.py --record video/build/match.npz, video/record_opening.py, the clips from voice.py and cut_voice.py, the music, the simulated rinks in
data/, and the Fredoka font (path in stage.py)."""
import os, subprocess, sys, tempfile
from multiprocessing import get_context
import numpy as np
from stage import *
from gen import GRID, PRACTICE
ROOT = os.path.join(HERE, ".."); FPS = 60; NAVY = (13, 27, 42); PAPER = (247, 249, 252); INK = (29, 39, 51); SOFT = (102, 113, 125)
C = np.load(sys.argv[1]); LEN = [len(C["c%d" % i]) / float(C["rate"]) for i in range(17)]
M = np.load(HERE + "/build/match.npz", allow_pickle=True); LOG = list(M["log"]); OPEN = np.load(HERE + "/build/opening.npz", allow_pickle=True)["log"][0]; FIELD = M["fields"]
P1, T1, T2, T3, T4, P2, T5, T6 = LOG[:5], LOG[5], LOG[6], LOG[7], LOG[8], LOG[9:14], LOG[14], LOG[15]
for x in [OPEN] + LOG: a = x["tape"] = x["tape"].copy(); a[:241, 15:22] = [*rk.START, .42, 1, 0, 0, 0]        # the stone waits at its spot while the arm gets ready
def miss(x): return 100 * np.linalg.norm(x["stop"] - x["button"])
def dur(x): return len(x["tape"]) / 100
SAY, SCENES, now = [], [], [0.]
def scene(f, length, *say):
    """say: (line number, seconds after the scene starts)"""
    for n, at in say: SAY.append((n, now[0] + at))
    SCENES.append((now[0], length, f)); now[0] += length
def lerp(a, b, t): return np.array(a, float) + (np.array(b, float) - np.array(a, float)) * ease(t)
SIDE = ((1.72, .75, .40), 1.62, 128, -27); CLOSE = ((1.66, .77, .41), 1.25, 142, -24); TOP = ((1.80, .75, .4), 1.42, 90, -89.5); LOW = ((1.55, .76, .44), 1.35, 168, -15)
def cam(a, b=None, t=0): b = b or a; return [lerp(x, y, t) for x, y in zip(a, b)]
def ruler(S, im, a, b, label, alpha=1., col=NAVY):
    (x0, y0), (x1, y1) = S.at(*a, .445), S.at(*b, .402); d = ImageDraw.Draw(im)
    if alpha > .5: d.line((x0, y0, x1, y1), fill=(255, 255, 255), width=8); d.line((x0, y0, x1, y1), fill=ORANGE, width=4)
    if label: text(im, ((x0 + x1) / 2, min(y0, y1) - 62), label, 52, box=col, alpha=alpha)
def spot(x, a=1.): return [("disc", *x["P"][x["pick"]], .013, (.95, .65, 0, a), .4026), ("disc", *x["P"][x["pick"]], .006, (1, 1, 1, a), .4030)]
def caption(im, s, a=1.): text(im, (W / 2, H - 70), s, 38, box=NAVY, alpha=a)
def throw(S, x, t, view, t0=1.7, label=None, delay=0, note=None, predicted=True, extra=(), above=False):
    """One recorded throw in real time; then the measured miss."""
    u = t0 + max(t - delay, 0); end = dur(x) - t0 + delay; S.pose(x["tape"], u)
    if above:                                      # swing overhead: from the side, the stone hides a sideways miss
        mid = (x["stop"] + x["button"]) / 2; view = cam(view, ((*mid, .4), max(.62, 2.6 * miss(x) / 100), 90, -89.5), (t - end + .5) / 1.0)
    im = S.draw(*view, x["button"], (spot(x) if predicted else []) + list(extra))
    if predicted and t < 2.2: q = S.at(*x["P"][x["pick"]]); text(im, (q[0], q[1] - 46), "predicted stop", 32, box=NAVY, alpha=min(1, (2.2 - t) * 3))
    if t > end + (.45 if above else 0):
        a = ease((t - end - (.45 if above else 0)) * 4); ruler(S, im, x["stop"], x["button"], None if above else label or "%.1f cm" % miss(x), a)
        if above: text(im, (W / 2, 110), label or "%.1f cm" % miss(x), 84, box=NAVY, alpha=a)
    if note: caption(im, note, ease(t * 2))
    return im
# ---- opening
e0 = dur(OPEN) - 1.3 + 2.0
def s_open(S, t):
    im = throw(S, OPEN, t, cam(LOW, ((1.75, .78, .43), 1.35, 158, -17), (t - 4) / 5), 1.3, "%.0f cm" % miss(OPEN), 2.0, predicted=False); a = ease((t - e0 - 1.9) * 3)
    caption(im, "aimed with practice stones from a different rink", ease((t - e0) * 4))
    if a > 0: im = Image.blend(im, Image.new("RGB", im.size, NAVY), .55 * a); text(im, (W / 2, 250), "ROBOT CURLING", 150, alpha=a, weight=700); text(im, (W / 2, 385), "on ice I have never seen", 60, alpha=a, fill=(190, 214, 240))
    return im
scene(s_open, e0 + 4.6, (0, .4), (1, e0 + .7))
# ---- the hidden ice
def shown(k): R = rk.Rink.__new__(rk.Rink); R.field = FIELD[k]; return [(R.mu(x, y), x, y) for x in np.arange(1.3, 2.7, .05) for y in np.arange(.36, 1.16, .05)]
MID = [np.exp(np.log([m for m, _, _ in shown(k)]).mean()) for k in (0, 1)]
def ice_map(S, t, k, a, view=TOP): S.pose(P1[0]["tape"], .5); S.hide_stone(); return S.draw(*view, None, friction_tiles(FIELD[k], MID[k], .9 * a) if a > .02 else ())
def extreme(k, sign): return max((m * sign, x, y) for m, x, y in shown(k) if 1.5 < x < 2.45 and .42 < y < 1.08)[1:]
def s_ice(S, t):
    im = ice_map(S, t, 0, ease((t - 2.9) / 1.2), cam(SIDE, TOP, (t - .8) / 2.4)); f = LEN[2] / 9.14
    for at, sg, s in ((4.5 * f, -1, "smooth"), (5.8 * f, 1, "rough")):
        if t > at: text(im, S.at(*extreme(0, sg)), s, 46, box=NAVY, alpha=ease((t - at) * 4))
    if t > 7.2 * f:
        g = M["tilts"][0]; g = g / np.linalg.norm(g); a = np.array([1.95, .75]); p, q = S.at(*(a - .16 * g)), S.at(*(a + .16 * g)); d = ImageDraw.Draw(im); v = np.subtract(q, p); v = v / np.linalg.norm(v); w = np.array([-v[1], v[0]])
        d.line((*p, *q), fill=RED, width=16); d.polygon([tuple(q + v * 44), tuple(q + w * 32), tuple(q - w * 32)], fill=RED); text(im, tuple(p - 46 * v * np.array([1.6, 1])), "downhill", 42, box=RED)
    caption(im, "blue: smooth   orange: rough   (I can't see this)", ease((t - 3.4) * 2)); return im
scene(s_ice, LEN[2] + 1.0, (2, .4))
# ---- practice
def practice(S, t, L, speed, view, title):
    lens = [(dur(x) - 2.2) / speed + .12 for x in L]; k, u = 0, t
    while k < 4 and u > lens[k]: u -= lens[k]; k += 1
    S.pose(L[k]["tape"], 2.2 + u * speed); n = k + (u > lens[k] - .12); im = S.draw(*view, None, [("disc", *x["stop"], .030, (.96, .45, .19, 1)) for x in L[:n]])
    for i, x in enumerate(L[:n]): q = S.at(*x["stop"]); text(im, q, str(i + 1), 30)
    d = ImageDraw.Draw(im); x0, y0 = W - 620, 50; d.rounded_rectangle((x0, y0, x0 + 560, y0 + 92 + 52 * 5), 20, fill=NAVY); text(im, (x0 + 30, y0 + 40), title, 34, anchor="lm", fill=(190, 214, 240))
    for i, x in enumerate(L[:n]): text(im, (x0 + 30, y0 + 96 + 52 * i), "%d.  aim %+.0f°, power %.0f%%   stops at %.2f m" % (i + 1, x["aim"], 100 * x["power"], x["stop"][0] - rk.START[0]), 28, anchor="lm", weight=500)
    caption(im, "%gx speed" % speed); return im
def plen(L, speed): return sum((dur(x) - 2.2) / speed + .12 for x in L)
WIDE = ((2.15, .78, .4), 2.35, 118, -32)
scene(lambda S, t: practice(S, t, P1, 2.5, WIDE, "Five practice stones"), max(plen(P1, 2.5) + .8, LEN[3] + .6), (3, .3))
# ---- the table and the 420 futures
D2 = np.linalg.norm(T1["P"] - T1["button"], axis=1); ORDER = np.argsort(GRID[:, 1] + .001 * GRID[:, 0])
def dots(x, k, pick=0.):
    near = np.clip(1 - np.linalg.norm(x["P"] - x["button"], axis=1) / .45, 0, 1); return [("disc", *x["P"][i], .0075 + .004 * near[i], (*(np.array([.38, .46, .58]) * (1 - near[i]) + np.array(BLUE) / 255. * near[i]), 1 - .6 * pick), .4024) for i in ORDER[:k] if x["P"][i][0] < 3.4]
E0 = np.load(ROOT + "/context/earlier_rinks.npz")
def s_table(S, t):
    t4 = 6.1 * LEN[4] / 11.26; S.pose(T1["tape"], .5); pick = ease((t - LEN[4] - .9) * 3); k = int(420 * ease((t - t4) / 4.2)); im = S.draw(*cam(SIDE, ((1.95, .76, .4), 1.9, 112, -48), (t - t4 + 1) / 3), T1["button"] if t > t4 - .5 else None, dots(T1, k, pick) + (spot(T1) if pick > 0 else []))
    a = 1 - ease((t - t4 + .3) * 2)
    if a > 0:                                     # the table: earlier rinks scroll by, today's five sit at the bottom
        B = Image.blend(im, Image.new("RGB", im.size, NAVY), .86 * a); X = (330, 620, 900, 1230, 1540)
        for x, s in zip(X, ("rink", "aim", "power", "stopped at (m)", "sideways (m)")): text(B, (x, 120), s, 36, fill=(150, 180, 212), alpha=a)
        off = t * 7
        for r in range(12):
            j = int(off) + r; rk_, sh = j * 7 % 200, j * 11 % 40; yy = 190 + 54 * (r - off % 1)
            if yy < 165: continue
            for x, s in zip(X, ("earlier no. %d" % (rk_ + 1), "%+.0f°" % E0["shots"][rk_, sh, 0], "%.0f%%" % (100 * E0["shots"][rk_, sh, 1]), "%.2f" % (E0["stops"][rk_, sh, 0] - rk.START[0]), "%+.2f" % (E0["stops"][rk_, sh, 1] - rk.START[1]))): text(B, (x, yy), s, 32, alpha=.75 * a, weight=450)
        ImageDraw.Draw(B).rectangle((180, 800, 1740, 1060), fill=NAVY)
        for i, q in enumerate(P1):
            for x, s in zip(X, ("TODAY", "%+.0f°" % q["aim"], "%.0f%%" % (100 * q["power"]), "%.2f" % (q["stop"][0] - rk.START[0]), "%+.2f" % (q["stop"][1] - rk.START[1]))): text(B, (x, 825 + 50 * i), s, 34, fill=(255, 176, 120), alpha=a)
        im = Image.blend(im, B, a)
    else: caption(im, "each dot: where TabPFN says one possible shot would stop" if pick <= 0 else "this one", 1)
    return im
scene(s_table, LEN[4] + 1.0 + LEN[5] + .9, (4, .4), (5, LEN[4] + .9))
# ---- three shots
def shot(x, view, line, tail=.5, t0=1.9, **k): L = dur(x) - t0; scene(lambda S, t: throw(S, x, t, view, t0, above=True, **k), L + .5 + LEN[line] + tail, (line, L + .5))
def view(x, az, el, dist):
    """Look between the arm and wherever the stone and the button end up."""
    far = max(x["button"][0], x["stop"][0]); return ((.42 * rk.START[0] + .58 * far, .76, .41), dist * (.55 + .45 * (far - rk.START[0]) / .5), az, el)
shot(T1, view(T1, 142, -24, 1.0), 6); shot(T2, view(T2, 62, -28, 1.1), 7); shot(T3, view(T3, 90, -75, .95), 8)
# ---- the ice changes
def s_swap(S, t):
    u = ease((t - 1.3) / .9); im = Image.blend(ice_map(S, t, 0, 1), ice_map(S, t, 1, 1), u) if 0 < u < 1 else ice_map(S, t, int(u >= 1), 1)
    text(im, (W / 2, 90), "someone changes the ice", 60, box=RED, alpha=ease((t - .9) * 3)); caption(im, "I was not told"); return im
scene(s_swap, LEN[9] + .7, (9, .3)); V4 = view(T4, 136, -28, 1.0); shot(T4, V4, 10, label="%.0f cm" % miss(T4))
# ---- it notices
def s_notice(S, t):
    S.pose(T4["tape"], 99); im = S.draw(*cam(V4, (V4[0], V4[1] * .9, 128, -38), t / 3), T4["button"], spot(T4)); p, q = S.at(*T4["P"][T4["pick"]]), S.at(*T4["stop"], .44)
    text(im, (p[0], p[1] + 62), "expected", 40, box=(150, 100, 0)); text(im, (q[0], q[1] - 62), "actual", 40, box=RED)
    if t > 7.0 * LEN[11] / 9.05: text(im, (W / 2, 120), "Something has changed.\nFive more practice stones, please.", 56, box=NAVY, alpha=ease((t - 7.0 * LEN[11] / 9.05) * 3))
    caption(im, "in 100 tests I noticed within two shots 92 times", ease((t - 1.2) * 2)); return im
scene(s_notice, LEN[11] + .5, (11, .3)); scene(lambda S, t: practice(S, t, P2, 3.5, ((1.95, .76, .4), 2.0, 118, -32), "Five more, on the new ice"), plen(P2, 3.5) + .5)
shot(T5, view(T5, 142, -24, 1.0), 12); shot(T6, view(T6, 60, -30, 1.1), 13, tail=.7)
# ---- a thousand stones
def stops(name):
    o, b, s = [], None, np.load(ROOT + "/results/plain_final_5_%s.npz" % name); To = np.concatenate([np.load(ROOT + "/data/final%d.npz" % i)["out"][:, 10:, :2] for i in range(5)]); return 100 * (To[np.arange(100)[:, None], s["shot"]] - s["buttons"]).reshape(-1, 2)
PANELS = [("Me (TabPFN)", "tabpfn35", BLUE, 2.0), ("Simple physics", "physics_even", (120, 130, 142), 5.6), ("Physics, told the\nice is patchy", "physics_patchy", (120, 130, 142), 8.5)]; OFF = [stops(p[1]) for p in PANELS]; SHUF = np.random.default_rng(0).permutation(1000)
def s_targets(S, t):
    im = Image.new("RGB", (W * 2, H * 2), PAPER); d = ImageDraw.Draw(im); f = LEN[14] / 14.53
    for (nm, key, col, at), o, cx in zip(PANELS, OFF, (340, 960, 1580)):
        if t < at * f - .3: continue
        for r, c in ((15, (205, 220, 242)), (10.5, (255, 255, 255)), (6, (246, 214, 214)), (2.2, (255, 255, 255))): R = r * 17 * 2; d.ellipse((cx * 2 - R, 1060 - R, cx * 2 + R, 1060 + R), fill=c)
        n = int(1000 * np.clip((t - at * f) / 2.2, 0, 1)); o = o[SHUF[:n]]; o = o[np.abs(o).max(1) < 17.5]
        for x, y in o: X, Y = cx * 2 + y * 34, 1060 - x * 34; d.ellipse((X - 6, Y - 6, X + 6, Y + 6), fill=col)
    im = im.resize((W, H), Image.LANCZOS)
    for (nm, key, col, at), cx in zip(PANELS, (340, 960, 1580)):
        a = ease((t - at * f) * 2); text(im, (cx, 190), nm, 46, fill=INK, alpha=a); m = np.median(np.load(ROOT + "/results/plain_final_5_%s.npz" % key)["miss"]) * 100; text(im, (cx, 880), "%.1f cm" % m, 76, fill=BLUE if key == "tabpfn35" else INK, alpha=ease((t - at * f - 1.6) * 2), weight=700)
    text(im, (W / 2, 70), "100 rinks I had never seen, 1,000 stones per method", 42, fill=SOFT); text(im, (W / 2, 975), "typical (median) distance from the button, after five practice stones.  Off the chart: %s stones" % ", ".join(str(int((np.abs(o).max(1) >= 17.5).sum())) for o in OFF), 34, fill=SOFT)
    text(im, (W / 2, 1030), "also level: ridge regression fed by the physics fit, 2.5 cm", 30, fill=SOFT, alpha=ease((t - 12 * f) * 2)); return im
scene(s_targets, LEN[14] + .9, (14, .4))
# ---- few rinks
K = (10, 25, 50, 100, 200)
def curve(nm): return [100 * np.median(np.load(ROOT + ("/results/curve_%s_%d.npz" % (nm, k) if nm != "tabpfn35" or k < 200 else "/results/plain_final_5_tabpfn35.npz"))["miss"]) for k in K]
CU = [("boosted trees (CatBoost)", curve("catboost_b"), ORANGE, 4.6), ("me (TabPFN)", curve("tabpfn35"), BLUE, 7.1)]
def s_curve(S, t):
    im = Image.new("RGB", (W * 2, H * 2), PAPER); d = ImageDraw.Draw(im); f = LEN[15] / 8.46; X = lambda i: 2 * (330 + 310 * i); Y = lambda v: 2 * (900 - 98 * v)
    for v in range(0, 8, 2): d.line((X(0) - 100, Y(v), X(4) + 60, Y(v)), fill=(222, 228, 235), width=3)
    for nm, v, c, at in CU:
        u = 4 * ease((t - at * f + 1.6) / 2.2); pts = [(X(i), Y(v[i])) for i in range(int(u) + 1)]
        if u < 4 and u > 0: i = int(u); pts.append((X(u), Y(v[i] + (v[i + 1] - v[i]) * (u - i))))
        if u > 0: d.line(pts, fill=c, width=14, joint="curve"); [d.ellipse((x - 22, y - 22, x + 22, y + 22), fill=c, outline=PAPER, width=5) for x, y in pts[:int(u) + 1]]
    im = im.resize((W, H), Image.LANCZOS); text(im, (W / 2, 80), "How much experience do I need?", 56, fill=INK)
    for i, k in enumerate(K): text(im, (X(i) / 2, 945), str(k), 36, fill=SOFT)
    text(im, (W / 2, 1000), "earlier rinks I have seen", 34, fill=SOFT); text(im, (W / 2, 1048), "ridge regression keeps pace with TabPFN only if it is also given the physics fit", 28, fill=SOFT, alpha=ease((t - 8 * f) * 2)); text(im, (190, 180), "typical miss", 32, fill=SOFT)
    for v in range(0, 8, 2): text(im, (215, Y(v) / 2), "%d cm" % v, 32, fill=SOFT)
    for (nm, v, c, at), dy in zip(CU, (-60, 62)): a = ease((t - at * f) * 2); text(im, (X(1) / 2 + 10, Y(v[1]) / 2 + dy), "%.1f cm" % v[1], 54, fill=INK, alpha=a, anchor="lm" if dy < 0 else "mm"); text(im, (X(2) / 2 + 130, Y(v[2]) / 2 + dy * 1.25), nm, 40, fill=INK, alpha=a)
    return im
scene(s_curve, LEN[15] + .9, (15, .4))
# ---- the end
def s_end(S, t):
    S.pose(T1["tape"], 99); a = ease((t - LEN[16] - .5) * 2); im = S.draw(*cam(view(T1, 150, -20, .85), view(T1, 158, -17, 1.15), t / 8), T1["button"])
    if a > 0:
        im = Image.blend(im, Image.new("RGB", im.size, NAVY), .72 * a); text(im, (W / 2, 330), "ROBOT CURLING", 120, alpha=a, weight=700); text(im, (W / 2, 480), "TabPFN-3.5 on your own computer.  Free.", 52, alpha=a, fill=(190, 214, 240)); text(im, (W / 2, 600), "github.com/tmacleod/tabpfn_advent_day17", 54, alpha=a)
        text(im, (W / 2, 735), "Think you can do better?  Play me:  tmacleod.github.io/tabpfn_advent_day17/play", 40, alpha=a, weight=600, fill=(255, 196, 150))
        text(im, (W / 2, 850), "Every stone is a recorded throw. The match is the most typical of the 20 we played.\nThe voice is computer-made. Music credits are in the README.", 30, alpha=a, weight=450, fill=(170, 190, 212))
    return im
scene(s_end, LEN[16] + 5.5, (16, .4)); TOTAL = now[0]
def picture(S, t):
    for a, n, f in SCENES:
        if t < a + n: return f(S, t - a)
    return SCENES[-1][2](S, t - SCENES[-1][0])
def part(job):
    k, a, b, tmp = job; S = Stage(); f = os.path.join(tmp, "%03d.mp4" % k); e = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "3", f], stdin=subprocess.PIPE)
    for i in range(a, b): e.stdin.write(picture(S, i / FPS).tobytes())
    e.stdin.close(); assert e.wait() == 0; return f
def sound(picture_, out, music):
    """Voice and music under a silent picture; the music ducks when the robot speaks."""
    rate = int(C["rate"]); track = np.zeros(int(TOTAL * rate) + rate, np.float32)
    for k, s in SAY: x = C["c%d" % k]; i = int(s * rate); track[i:i + len(x)] += x
    np.save(out + ".voice.npy", track); import wave
    with wave.open(out + ".voice.wav", "wb") as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes((np.clip(track[:int(TOTAL * rate)], -1, 1) * 32767).astype(np.int16).tobytes())
    os.remove(out + ".voice.npy"); snd = (f"[1:a]aresample=48000,highpass=f=70,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=160:makeup=2,loudnorm=I=-17:TP=-2:LRA=9,aresample=48000,pan=stereo|c0=c0|c1=c0,asplit[v][key];"
        f"[2:a]aresample=48000,atrim=0:{TOTAL},loudnorm=I=-24:TP=-4:LRA=7,aresample=48000,pan=stereo|c0=c0|c1=c1,afade=t=in:d=0.8,afade=t=out:st={TOTAL - 3.5}:d=3.5[m];[m][key]sidechaincompress=threshold=0.015:ratio=5:attack=80:release=700,volume=3dB[low];[low][v]amix=inputs=2:normalize=0,alimiter=limit=0.89[a]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", picture_, "-i", out + ".voice.wav", "-i", music, "-filter_complex", snd, "-map", "0:v", "-map", "[a]", "-t", "%.3f" % TOTAL, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True); print("done", out)
if __name__ == "__main__":
    opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d; T_ = [a for a, n, f in SCENES]; change, again = T_[8] + 1.3, dict(SAY)[13]
    print("the ice changes at %.2f s, friends again at %.2f s, film %.2f s" % (change, again, TOTAL))
    print("film: %.1f s" % TOTAL, [(n, round(s, 1)) for n, s in SAY], flush=True); over = [(a[0], b[0]) for a, b in zip(SAY, SAY[1:]) if a[1] + LEN[a[0]] > b[1]]; assert not over, over
    if "--remix" in sys.argv: sound(opt("--remix"), sys.argv[2], opt("--music")); sys.exit()          # same picture, other music
    if "--still" in sys.argv:
        ts, out = sys.argv[sys.argv.index("--still") + 1:][:2]; S = Stage(); ims = [picture(S, float(t)).resize((960, 540), Image.LANCZOS) for t in ts.split(",")]; o = Image.new("RGB", (1920, 540 * ((len(ims) + 1) // 2))); [o.paste(im, (960 * (i % 2), 540 * (i // 2))) for i, im in enumerate(ims)]; o.save(out); sys.exit()
    out = sys.argv[2]; n = int(TOTAL * FPS); w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8; cut = np.linspace(0, n, w * 4 + 1).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        with get_context("spawn").Pool(w) as Q: files = Q.map(part, [(k, a, b, tmp) for k, (a, b) in enumerate(zip(cut, cut[1:]))], chunksize=1)
        open(tmp + "/list.txt", "w").write("".join("file '%s'\n" % f for f in files)); subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", tmp + "/list.txt", "-c", "copy", out + ".silent.mp4"], check=True)
    sound(out + ".silent.mp4", out, opt("--music"))
