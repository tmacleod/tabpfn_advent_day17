"""Every number and chart in the README, rebuilt from results/ in seconds: no simulator, no model, no tokens.  python make_report.py"""
import json, os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "sim")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from models import versus
BLUE, ORANGE, AQUA, YELLOW, INK, SOFT, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#1d2733", "#66717d", "#c3cad2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#d9dee3", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 160})
NAMES = dict(tabpfn4="TabPFN-4, hosted", tabpfn35="TabPFN-3.5, on your computer (drives the robot)", perfect="Perfect knowledge of the ice", physics_patchy="Physics, told the ice is patchy (63 numbers fitted)", physics_expert="Physics, told about patches and the curling law", ridge_c="Ridge regression + physics fit", catboost_c="CatBoost + physics fit",
             catboost_b="CatBoost", physics_even="Physics: one friction, one tilt", ridge_b="Ridge regression", ridge_a="Ridge regression, practice stones only", nearest="Repeat the nearest practice stone", best_possible="Luckiest of the 420 shots")
def get(ice, n, k):
    f = "results/%s_final_%d_%s.npz" % (ice, n, k); return np.load(f) if os.path.exists(f) else None
out = ["# Results, rebuilt by make_report.py\n"]
def say(*a): s = " ".join(map(str, a)); out.append(s); print(s)
for ice in ("plain", "pebbled"):
    say("\n## %s ice: 100 unseen rinks, 10 buttons each\n" % ice.capitalize()); say("| | Median miss, 5 stones | Within 5 cm | TabPFN-3.5 against it | Median miss, 10 stones | Within 5 cm | TabPFN-3.5 against it |"); say("|---|---|---|---|---|---|---|")
    for k, nm in NAMES.items():
        d = [get(ice, n, k) for n in (5, 10)]
        if d[0] is None: continue
        c = []
        for n, x in zip((5, 10), d):
            m = x["miss"]; v = versus(get(ice, n, "tabpfn35")["miss"], m); c += ["%.1f cm" % (100 * np.median(m)), "%.0f%%" % (100 * (m < .05).mean()), "" if k in ("tabpfn35", "perfect", "best_possible") else "%+.0f%% [%+.0f, %+.0f]" % v]
        say("| " + " | ".join([nm] + c) + " |")
say("\nNegative: TabPFN-3.5 is closer. Brackets: 95% interval from resampling whole rinks. TabPFN-3.5's 80% ranges held the true stop", ", ".join("%.0f%%" % (100 * x) for x in get("plain", 5, "tabpfn35")["inside80"]), "of the time (along, across).")
say("\n## Fewer earlier rinks (plain ice, 5 stones, median miss in cm)\n"); K = (10, 25, 50, 100, 200); L = dict(tabpfn35="TabPFN-3.5", catboost_b="CatBoost", ridge_b="Ridge", ridge_c="Ridge + physics"); cur = {}
say("| | " + " | ".join("%d rinks" % k for k in K) + " |"); say("|---" * 6 + "|")
for k, nm in L.items():
    ms = [np.load("results/curve_%s_%d.npz" % (k, r))["miss"] if os.path.exists("results/curve_%s_%d.npz" % (k, r)) else get("plain", 5, k)["miss"] for r in K]; cur[k] = [100 * np.median(m) for m in ms]; say("| %s | " % nm + " | ".join("%.1f" % v for v in cur[k]) + " |")
    if k == "tabpfn35": tab = ms
    else: say("| *TabPFN-3.5 against it* | " + " | ".join("%+.0f%% [%+.0f, %+.0f]" % versus(a, b) for a, b in zip(tab, ms)) + " |")
mx, sw = json.load(open("results/mixup.json")), json.load(open("results/swap.json"))["results"]
say("\n## Does it read today's ice?\n\nOwn rink's practice stones: %.1f cm. Another rink's: %.1f cm." % (mx["5"]["own"], mx["5"]["other"]))
say("\n## The ice changes mid-match (100 matches with a swap, 100 without)\n"); say("| | Noticed within two shots | False alarms per unchanged match | Typical miss before | First shot on the new ice | After new practice | From the third shot on, all matches |"); say("|---|---|---|---|---|---|---|")
for k, nm in (("tabpfn35", "TabPFN, its own range for each shot"), ("tabpfn35_fixed", "TabPFN, one fixed range"), ("ridge_b", "Ridge, one fixed range")): o = sw[k]; say("| %s | %.0f%% | %.0f%% | %.1f cm | %.1f cm | %.1f cm | %.1f cm |" % (nm, 100 * o["noticed_within_2"], 100 * o["false_alarm"], o["median_before"], o["first_shot_on_new_ice"], o["after_repractice"], o["from_third_shot_on"]))
say("\nWithout the alarm, TabPFN still misses by %.1f cm from the third shot on." % sw["tabpfn35_never"]["from_third_shot_on"])
LM = json.load(open("results/live_matches.json")); say("\n## Twenty live matches: three shots, a swap, three shots\n\nMisses in cm; * means the robot raised the alarm. Buttons are drawn blindly, so some are out of reach. Noticed within two shots: %d of 20. Medians: before %.1f, first after the swap %.1f, after new practice %.1f.\n" % (LM["noticed"], *LM["medians"])); say("| Match | Before | After the swap |"); say("|---|---|---|")
for n, r in LM["matches"].items(): c = ["%.1f%s" % (m, "\\*" if al else "") for _, m, al in r]; say("| %s%s | %s | %s |" % (n, " (filmed)" if int(n) == LM["film"] else "", ", ".join(c[:3]), ", ".join(c[3:])))
say("\n## Checks asked for by reviewers, five stones, plain ice\n\nButtons chosen without looking at the scored throws: " + "; ".join("%s %.1f cm" % (NAMES[k], v[0]) for k, v in json.load(open("results/review_targets.json")).items()) + ".\n\nCatBoost as two separate models, tuned at each size: " + "; ".join("%d rinks %.1f cm" % (k, 100 * np.median(np.load("results/review_catsep_5_%d.npz" % k)["miss"])) for k in K) + ".")
R1 = np.load("results/round_one.npz"); say("\n## Round one (PROTOCOL.md): 20 other rinks, 10 buttons each\n"); say("| | 5 stones | within 5 cm | 10 stones | within 5 cm |"); say("|---|---|---|---|---|")
for k, nm in (("tabpfn_b", "TabPFN-3.5"), ("tabpfn_a", "TabPFN-3.5, practice stones only, no earlier rinks"), ("ridge_a", NAMES["ridge_a"]), ("ridge_b", NAMES["ridge_b"]), ("ridge_c", NAMES["ridge_c"]), ("physics_even", NAMES["physics_even"]), ("physics_patchy", NAMES["physics_patchy"])): say("| %s | " % nm + " | ".join("%.1f cm | %.0f%%" % (100 * np.median(R1["%s|%d" % (k, n)]), 100 * (R1["%s|%d" % (k, n)] < .05).mean()) for n in (5, 10)) + " |")
say("\n## Bad misses after five stones (looked at afterwards, not planned)\n"); say("| | over 10 cm | over 20 cm | worst |"); say("|---|---|---|---|")
for k in ("tabpfn35", "tabpfn4", "physics_patchy", "ridge_c", "catboost_b", "physics_even", "ridge_b"): m = 100 * get("plain", 5, k)["miss"]; say("| %s | %d of 1,000 | %d | %.0f cm |" % (NAMES[k], (m > 10).sum(), (m > 20).sum(), m.max()))
say("\nAll ten of the patchy physics model's misses over 20 cm are on one rink.")
open("results/REPORT.md", "w").write("\n".join(out) + "\n"); os.makedirs("docs", exist_ok=True)
# 1. who stops closest
ks = [k for k in ("perfect", "tabpfn4", "tabpfn35", "physics_patchy", "ridge_c", "catboost_b", "physics_even", "ridge_b", "nearest") if get("plain", 5, k) is not None]; v = [100 * np.median(get("plain", 5, k)["miss"]) for k in ks]
fig, ax = plt.subplots(figsize=(10.5, 4.9)); y = np.arange(len(ks))[::-1]; ax.barh(y, v, .62, color=[BLUE if "tabpfn" in k else GREY for k in ks])
for i, k, x in zip(y, ks, v): ax.text(x + .1, i, "%.1f cm" % x, va="center", color=INK, weight="bold" if "tabpfn" in k else "normal")
ax.set_yticks(y, [NAMES[k] for k in ks], color=INK); ax.tick_params(length=0); ax.set_xticks([]); ax.spines[["bottom", "left"]].set_visible(False); ax.set_xlim(0, max(v) * 1.12)
fig.suptitle("How far from the button the stone stops, after five practice stones", x=.01, ha="left", weight="bold", size=14); fig.text(.01, .9, "Typical (median) miss. 100 unseen rinks, 1,000 shots per method. Shorter is better.", color=SOFT); fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig("docs/who_stops_closest.png"); plt.close()
# 2. few earlier rinks
fig, ax = plt.subplots(figsize=(9, 4.9)); x = np.arange(5)
for k, c in zip(L, (BLUE, ORANGE, AQUA, YELLOW)): ax.plot(x, cur[k], "-o", color=c, lw=2.4, ms=8, mec="white", mew=1.5, label=L[k])
ax.set_xticks(x, K); ax.set_xlabel("Earlier rinks it has seen (40 stones each)"); ax.set_ylim(0, 7.2); ax.set_ylabel("Typical miss (cm)"); ax.grid(axis="y", color="#edf0f3"); ax.set_axisbelow(True)
for k, j, dy in (("catboost_b", 0, .28), ("tabpfn35", 0, -.5), ("tabpfn35", 1, .3), ("catboost_b", 1, .28)): ax.text(x[j] + .06, cur[k][j] + dy, "%.1f" % cur[k][j], color=INK, size=11)
ax.legend(frameon=False, loc="upper right"); fig.suptitle("TabPFN needs far less experience than boosted trees", x=.01, ha="left", weight="bold", size=14); fig.text(.01, .9, "Ridge needs a physicist's help to keep up. Five practice stones, 100 unseen rinks.", color=SOFT); fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig("docs/few_rinks.png"); plt.close()
# 3. the swap
fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(-3, 6)
for k, c, nm in (("tabpfn35_never", GREY, "Never practises again"), ("tabpfn35", BLUE, "Notices, then practises again")): ax.plot(x, 100 * np.nanmedian(np.load("results/swap_%s.npy" % k), 0), "-o", color=c, lw=2.4, ms=8, mec="white", mew=1.5, label=nm)
ax.axvline(-.5, color=INK, lw=1, ls=(0, (4, 3))); ax.text(-.56, 23.2, "the ice changes", ha="right", color=INK); ax.set_xticks(x, ["3 before", "2 before", "1 before", "1st after", "2nd", "3rd", "4th", "5th", "6th"]); ax.set_ylim(0, 25); ax.set_ylabel("Typical miss (cm)"); ax.grid(axis="y", color="#edf0f3"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .45))
fig.suptitle("Nobody tells the robot that the ice has changed", x=.01, ha="left", weight="bold", size=14); fig.text(.01, .9, "100 matches. A stone stopping where TabPFN didn't expect it means: practise again.", color=SOFT); fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig("docs/ice_changes.png"); plt.close()
