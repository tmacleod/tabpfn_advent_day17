# Round two: rules fixed before any of these rinks were scored (Jan 1, 2027)

Round one (`PROTOCOL.md`) gave TabPFN a clear win over plain ridge and plain physics, but only a tie with ridge fed by the physics
fit. Four outside reviewers asked for a boosted-trees rival, more rinks, fewer earlier rinks, and ice that the physics wasn't
written for. Nothing about the robot, the ice, the practice shots or TabPFN's inputs changes.

**Fresh rinks:** 100 per kind of ice, never simulated before, 10 buttons each, 1,000 final shots. Same button rule as round one.
**Headline: 5 practice shots.** 10 is reported too. Score: median miss, and share within 5 cm. Intervals: 95% bootstrap over rinks.
**Tuning happens only on the 20 development rinks with plain ice** (CatBoost's settings; whether TabPFN should also
use its predicted spread when choosing a shot). Each method is then frozen.

**Rows:** TabPFN-3.5 (local, drives the robot), TabPFN-4 (hosted), CatBoost with the same information, CatBoost plus physics fit,
ridge a/b/c, physics (one friction + tilt), physics that knows the ice is patchy, nearest practice shot, best possible shot.

1. **Plain ice.** Does round one hold on 100 new rinks? Reported as it comes out.
2. **Pebbled ice.** As on real curling ice, friction rises as the stone slows (about 1/square root of speed). Learned methods get 200
   earlier pebbled rinks; the physics keeps its textbook equation, and we say so. An extra "expert" row has the right equation.
   *Keep as a headline only if* TabPFN's median miss is at least 20% below the best other non-expert row, interval excluding zero.
   Otherwise it is reported as what it is.
3. **How many earlier rinks?** 10, 25, 50, 100, 200 (nested), plain ice, 5 shots: TabPFN, CatBoost, ridge b and c.
4. **The ice changes mid-match.** 5 practice shots, 10 scored shots; in half of the matches the rink is swapped before shot 4, 5, 6 or 7.
   The robot is not told. Alarm: a stone stops where the prediction said was very unlikely; the robot then takes 5 new practice shots.
   Rivals: never re-practise; the same alarm on ridge b with one fixed spread. Alarm levels are set on the development rinks to at
   most 10% false alarms per unswapped match. *Keep the alarm only if* it goes off within two shots in at least 80% of swaps, with at most 15%
   false alarms, and the median miss after re-practising is under 3.5 cm. If ridge's alarm is as good, no advantage is claimed.

**Settled on the development rinks:** TabPFN chooses on its predicted stopping point alone; adding its spread helped at 5 shots (2.02 against 2.06 cm) and hurt at 10 (2.17 against 1.92).

5. **Does it really read today's ice?** (Added before scoring, from GPT Astra's review.) Give the robot the practice stones of a *different* rink
   (rink i gets rink i+37's) and play the same buttons. If the median miss doesn't grow by at least half, we don't claim it adapts.

**CatBoost settings, picked on the development rinks:** `catboost_settings.json` (best of four, separately with and without the physics fit).

**Correction, Jan 1:** in experiment 3 CatBoost first used the settings tuned with 200 rinks. That is unfair at 10 to 50, so it is now tuned on the development rinks at every size, from seven settings.

## After the results: what two outside reviewers (GPT Astra 6.2, Gemini Neon) changed
- **Buttons were accepted if one of the scored throws came within 3 cm.** Checked with buttons chosen from separate, wobble-free throws: TabPFN 2.4 cm, so this didn't flatter it.
- **Was it TabPFN's own range that noticed the swap?** Not shown: one fixed range does as well. The claim was dropped.
- **CatBoost as two separate models:** no better.
- **The first film redrew buttons until the robot expected to come within 2 cm.** That was unfair. Buttons are now drawn once; 20 live matches were played and the most typical one filmed.
