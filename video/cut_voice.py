"""Cut the narration into one clip per line of script.txt, at the pauses. python video/cut_voice.py VOICE.wav OUT.npz"""
import difflib, os, re, sys
import numpy as np, soundfile as sf
from faster_whisper import WhisperModel
LINES = [x.strip() for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "script.txt")) if x.strip()]
a, rate = sf.read(sys.argv[1], dtype="float32"); m = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=8); D = len(a) / rate; words = []
for s in np.arange(0, D, 20):                          # overlapping pieces; keep the middle of each
    x = np.interp(np.arange(s, min(s + 26, D), 1 / 16000), np.arange(len(a)) / rate, a).astype(np.float32)
    for g in m.transcribe(x, temperature=0, word_timestamps=True, condition_on_previous_text=False)[0]:
        for w in g.words:
            t = s + w.start
            if (s == 0 or t >= s + 3) and t < s + 23: words.append((re.sub(r"[^a-z0-9]", "", w.word.lower()), t, s + w.end))
print(" ".join(w[0] for w in words)); N = {"nought": "0", "point": "", "nine": "9", "seven": "7", "three": "3", "one": "1", "fortytwo": "42", "four": "4", "six": "6", "two": "2"}
script = [(re.sub(r"[^a-z0-9]", "", w.lower()), i) for i, l in enumerate(LINES) for w in l.replace("-", " ").split()]
A, Bw = [s[0] for s in script], [w[0] for w in words]; start = {}
for o in difflib.SequenceMatcher(None, A, Bw, autojunk=False).get_matching_blocks():
    for k in range(o.size): start[o.a + k] = o.b + k
first = [min(j for j, s in enumerate(script) if s[1] == i) for i in range(len(LINES))]
# quiet stretches
n = int(.02 * rate); e = np.sqrt(np.convolve(a * a, np.ones(n) / n, "same")); q = e < .012; ed = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0])); gaps = [(s / rate, t / rate) for s, t in zip(ed[::2], ed[1::2]) if t - s > .18 * rate]
cuts = [0.]
for i in range(1, len(LINES)):
    nx = next((words[start[j]][1] - .28 * (j - first[i]) for j in range(first[i], first[i] + 6) if j in start), None); pv = next((words[start[j]][2] for j in range(first[i] - 1, first[i] - 5, -1) if j in start), cuts[-1])
    nx = nx if nx is not None else pv + .6
    c = [g for g in gaps if g[1] > cuts[-1] + .3 and g[0] < nx + .5 and g[1] > pv - .5]; g = max(c, key=lambda g: (g[1] - g[0]) - .3 * abs((g[0] + g[1]) / 2 - (pv + nx) / 2)) if c else (pv, nx); cuts.append((g[0] + g[1]) / 2)
cuts.append(D); clips = []
for i, (s, t) in enumerate(zip(cuts, cuts[1:])):
    x = a[int(s * rate):int(t * rate)]; on = np.flatnonzero(np.abs(x) > .015); x = x[max(0, on[0] - int(.05 * rate)):on[-1] + int(.15 * rate)].copy(); f = int(.015 * rate); x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f); clips.append(x)
    print("%2d %5.1f-%5.1f  %.1fs  [%s]  <- %s" % (i, s, t, len(x) / rate, " ".join(w[0] for w in words if s - .05 <= (w[1] + w[2]) / 2 < t), LINES[i][:60]))
np.savez(sys.argv[2], rate=rate, **{"c%d" % i: c for i, c in enumerate(clips)})
