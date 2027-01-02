# Robot Curling

**Advent of TabPFN-4, Door 17: Give Tabby Limbs.**

**A simulated robot arm slides five practice stones on ice it has never seen. After that, its stones typically stop 2.4 cm from the button, the centre of the target. If someone changes the ice, it notices within two shots in 92 of 100 matches, and practises again. (It also raises a false alarm in 11 of 100 matches where nothing changed.)**

**[▶ Watch the film (2:17, sound on)](https://tmacleod.github.io/tabpfn_advent_day17/film.mp4)**  ·  **[🥌 Play against the robot](https://tmacleod.github.io/tabpfn_advent_day17/play/)** (in your browser, phone or computer)

![Five practice stones, a stone near the button, then the ice changes and the robot practises again](docs/match.gif)

In the Door 17 story, Elf Pine's robots keep dropping parcels on icy floors, and Pine has no time to tune a controller for every new surface. This is that problem as a game. The ice is smooth in some places, rough in others, and it leans. The robot is told none of that. It only sees where its stones stop.

## How it works

1. **Practise.** The arm plays the same five stones on every new rink.
2. **Predict.** [TabPFN](https://github.com/PriorLabs/TabPFN) reads one table: 7,000 shots from 200 earlier rinks, each next to that rink's five practice results. It then says where each of 420 possible shots (21 aims, 20 strengths) would stop on *this* rink. Nobody gave it an equation, and nothing is trained for the new rink.
3. **Throw.** The robot plays the shot predicted to stop nearest the button.
4. **Watch.** The robot knows where each stone should have stopped, and how sure it was. If one stops far from there, the ice has probably changed, and it asks for five new practice stones.

The arm is the 7-joint Fetch robot from [Gymnasium-Robotics](https://robotics.farama.org/envs/fetch/slide/), in the MuJoCo simulator, with a longer sheet of ice. Buttons are 30 to 90 cm away. The arm is clumsy on purpose: every push is off by about 0.3 degrees and 1% power.

## Play against it

[The game](https://tmacleod.github.io/tabpfn_advent_day17/play/) gives you and the robot the same hidden ice, five practice stones each and six targets. Part-way through, the ice is swapped and nobody says so. After its practice stones you see what TabPFN made of them: 420 dots, one for each shot it could play. Twice in a match you may throw again, because the robot is hard to beat otherwise. A tie at 3–3 goes to the smaller average miss.

The robot's side is real but recorded: TabPFN-3.5's predictions and the simulator's stops for the 100 test rinks are stored in the page. Your stones slide on a simpler copy of the same ice, written in JavaScript, which stops them a median of 1.3 cm from where the simulated arm's stones stopped, and within 4 cm nine times in ten. Part of that is the arm's own wobble. Every target is within 3 cm of a recorded shot, so the robot always has a fair chance. Stones don't collide.

## Run it yourself

You need Python 3.12. An NVIDIA graphics card makes it quick. TabPFN-3.5 is free and runs on your computer: accept its terms on [Hugging Face](https://huggingface.co/Prior-Labs/tabpfn_3_5) first, then log in with `hf auth login`. The 200 earlier rinks are included.

```bash
git clone https://github.com/tmacleod/tabpfn_advent_day17 && cd tabpfn_advent_day17
pip install -r requirements.txt
python play.py --rink 2 --change      # the match in the film
python play.py --rink 42              # another rink
```

## How good is it?

100 rinks it had never seen, 10 buttons on each, all within reach. [The rules were written first](PROTOCOL2.md).

![Typical miss after five practice stones, for each method](docs/who_stops_closest.png)

| After five practice stones | Typical miss (median) | Within 5 cm |
|---|---:|---:|
| Perfect knowledge of the ice, same 420 shots, same wobbly arm | 2.0 cm | 92% |
| TabPFN-4, hosted | 2.3 cm | 85% |
| Physics that is told the ice is patchy, and how patchy ice usually is | 2.4 cm | 84% |
| **TabPFN-3.5, on your computer: drives the robot** | **2.4 cm** | **82%** |
| Linear model (ridge regression), also given the simple physics fit below | 2.5 cm | 85% |
| Boosted trees (CatBoost), also given the simple physics fit below | 2.6 cm | 80% |
| Boosted trees (CatBoost), same information as TabPFN | 2.7 cm | 79% |
| Simple physics: one friction, one tilt | 3.7 cm | 64% |
| Linear model (ridge regression), same information as TabPFN | 3.8 cm | 63% |
| Repeat the practice stone that came closest | 8.0 cm | 26% |

- **It doesn't beat good physics. It matches it without being given any.** A physics model that is told how patchy this kind of ice usually is misses by 2.4 cm too. Ridge regression, once it is handed the simple physics fit, misses by 2.5.
- **It needs little experience.** With 25 earlier rinks TabPFN misses by 2.7 cm and CatBoost by 4.0. From 50 rinks to 200 TabPFN gains nothing more. CatBoost is still catching up at 200. (Ridge with the physics fit is just as quick: 2.5 cm at 25 rinks.)
- **It really reads today's ice.** Give it another rink's practice stones and the typical miss goes from 2.4 to 17.8 cm.

![Typical miss against the number of earlier rinks](docs/few_rinks.png)

## When the ice changes

In 100 matches we swapped the rink without telling the robot. It noticed within two shots in 92. The first stone on the new ice typically missed by 18 cm. From the third stone on the typical miss was 2.7 cm, counting the matches where it noticed nothing. With the alarm switched off, it stayed at 18. In 100 matches without a swap, it raised a false alarm in 11.

These matches were replayed from recorded throws. We also played [20 live ones](results/REPORT.md#twenty-live-matches-three-shots-a-swap-three-shots), with buttons drawn blindly, some out of reach. It noticed in 18. The film shows the most typical of the 20, picked by [a rule written beforehand](video/live_matches.py).

![Typical miss before and after the ice changes](docs/ice_changes.png)

## Where it doesn't help

- **Our [first test](PROTOCOL.md), on 20 rinks, was a fail by our own rule.** TabPFN had to beat every kind of ridge regression by 20%. Its typical miss was only 7% shorter than that of ridge with a physics fit. On the 100 rinks, after five stones, the two are too close to call.
- **Very slippery rinks can fool it.** There it is unsure of everything, so nothing surprises it. In live match 3 it missed by 17 to 31 cm after the swap and never noticed.
- **TabPFN's sense of how sure it is adds little to the alarm.** With one fixed limit for every shot, the robot noticed 93 swaps instead of 92 and raised 17 false alarms instead of 11.
- **It needs the earlier rinks.** With five practice stones and nothing else, it missed by 9.1 cm in our first test. Ridge regression missed by 4.6.
- **We expected a win on "pebbled" ice and didn't get one.** On real curling ice, friction grows as the stone slows. We gave the learned methods 200 such rinks and left the physics with its textbook equation. TabPFN missed by 2.7 cm, the patchy physics by 2.9, ridge with a physics fit by 2.7: too close to call. The patchy model absorbs the difference.
- **TabPFN-4 is only slightly better here:** 2.3 against 2.4 cm after five stones (8% before rounding), too close to call after ten. We tried it on plain ice only. TabPFN-3.5 drives the robot because it is free, runs on your own computer, and gives up little.
- **It is a simulation.** The earlier rinks come from the same simulator as the new ones, and every rink gets the same kind of hidden ice. We haven't tried a real robot.
- **Our first, smaller test flattered it:** 88% within 5 cm on 20 rinks, 82% on the 100.

[Every table, with intervals, 10 practice stones and both kinds of ice](results/REPORT.md)

## Rebuild the numbers

```bash
python make_report.py           # every number and chart above, from saved results: seconds, no model, no tokens
python -m pytest tests          # does the ice obey the textbook? a few seconds
```

<details><summary>Run the experiments again (about 30 minutes, free; TabPFN-4 is optional and costs 48,000 tokens)</summary>

```bash
cd tabpfn_advent_day17
for s in calib early0 early1 dev final0 final1 final2 final3 final4 pearly0 pearly1 pdev pfinal0 pfinal1 pfinal2 pfinal3 pfinal4; do python sim/gen.py $s; done      # simulate (32 cores: 10 minutes)
for s in early0 early1 dev final0 final1 final2 final3 final4 pearly0 pearly1 pdev pfinal0 pfinal1 pfinal2 pfinal3 pfinal4; do python sim/physics.py $s; done          # fit the physics
python sim/tune.py cat; python sim/fit.py plain dev 5 tab; python sim/fit.py plain dev 5 ridge
for ice in plain pebbled; do for n in 5 10; do for m in phys ridge cat tab; do python sim/fit.py $ice final $n $m; done; done; done
python sim/curve.py cheap 10 25 50 100 200; python sim/curve.py tab 10 25 50 100
python sim/swap.py; python sim/mixup.py; python video/live_matches.py
for i in 0 1 2 3 4; do python sim/floor.py $i; done; python sim/floor.py score
python sim/after_review.py targets; python sim/after_review.py cat 5 10 25 50 100 200
TABPFN_TOKEN=... python sim/hosted.py final --go && python sim/score_hosted.py                    # needs: pip install tabpfn-client
```

[Round one](PROTOCOL.md) used 20 other rinks: `sim/gen.py test`, `sim/physics.py test`, `sim/evaluate.py test`.

</details>

## Credits

[Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) (MIT) and [MuJoCo](https://mujoco.org). Code: Apache 2.0. Friction on pebbled ice follows A. R. Penner, *The physics of sliding cylinders and curling rocks* (2001).

**The film:** every stone is a recorded throw. In the opening one, the robot aims with another rink's practice stones, as the caption says. The robot tells the story itself, in a [computer-made voice](video/voice.py): Qwen3-TTS from a written description, not a real person's voice, [made to sound like a robot](video/robotize.py). Music: [*Chase*](https://opengameart.org/content/chase-2) by Adiutorium (CC0), from OpenGameArt.

**The game:** [one page, no libraries](docs/play/), with its data written by [`sim/export_game.py`](sim/export_game.py). Lettering: [Fredoka](docs/play/Fredoka-OFL.txt) (SIL Open Font License).

Built with Claude Code. Four AI models reviewed the plan; several of their checks are in the results.
