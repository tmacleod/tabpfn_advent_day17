"""Twenty live matches, all published, and a rule for which one to film.
THE RULE, written before they were played: for each match take (1) the median miss before the swap, (2) the first miss after it, (3) the median miss
once the robot has practised on the new ice. Film the match closest to the medians of these three over all twenty (smallest sum of absolute
log-ratios; misses under 1 cm count as 1 cm), among matches where the robot noticed within two shots. How often it didn't is reported."""
import json, os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from play import *
b = Brain(); R = {}
for n in range(1, 21):
    lines = []; r = match(b, n, 3, True, None, say=lines.append); R[n] = r; print(n, " ".join("%s%.1f%s" % ("| " if k == 3 else "", m, "!" if al else "") for k, (ice, m, al) in enumerate(r)), flush=True)
def three(r):
    after, known = [], False
    for ice, m, al in r[3:]:
        if known: after.append(m)
        known = known or al
    return [np.median([m for _, m, _ in r[:3]]), r[3][1], np.median(after) if after else np.nan]
T = np.maximum(np.array([three(R[n]) for n in R]), 1); med = np.nanmedian(T, 0); soon = np.array([R[n][3][2] or R[n][4][2] for n in R]); d = np.abs(np.log(T / med)).sum(1); d[~soon | np.isnan(d)] = np.inf; pick = int(d.argmin()) + 1
print("medians: before %.1f, first after the swap %.1f, after new practice %.1f cm. Noticed within two shots: %d of 20. False alarms before the swap: %d of 20. Film match %d" % (*med, soon.sum(), sum(any(x[2] for x in R[n][:3]) for n in R), pick))
json.dump(dict(matches=R, medians=list(med), noticed=int(soon.sum()), film=pick), open("results/live_matches.json", "w"), indent=0)
