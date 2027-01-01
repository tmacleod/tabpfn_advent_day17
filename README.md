# Robot Curling

**Advent of TabPFN-4, Door 17: Give Tabby Limbs.**

**A robot arm slides five practice stones on ice it has never seen. Then it puts the next one about 2.5 cm from the button. If someone changes the ice, it notices and practises again.**

**[▶ Watch the film (2:37, sound on)](https://tmacleod.github.io/tabpfn_advent_day17/film.mp4)**

![The robot's first filmed match: five practice stones, a stone on the button, then the ice changes](docs/match.gif)

Elf Pine's robots keep dropping parcels on icy floors, and Pine has no time to tune a controller for every new surface. This is that problem as a game. The ice is slippery in some places, sticky in others, and it leans. The robot is told none of that. It only sees where its stones stop.

## How it works

1. **Practise.** The arm plays the same five stones on every new rink.
2. **Predict.** [TabPFN](https://github.com/PriorLabs/TabPFN) reads one table: shots from 200 earlier rinks, each next to that rink's five practice results. It then says where each of 420 possible shots would stop on *this* rink. There are no physics equations in it, and no training run.
3. **Throw.** The robot plays the shot predicted to stop nearest the button.
4. **Watch.** TabPFN also says how sure it is. If a stone stops far outside that range, the ice has probably changed, and the robot asks for five new practice stones.

The arm is the 7-joint Fetch robot from [Gymnasium-Robotics](https://robotics.farama.org/envs/fetch/slide/) (MuJoCo), on a longer sheet. It is clumsy on purpose: every push is off by about 0.3 degrees and 1% power.

## Try it

You need Python 3.12 and, for speed, an NVIDIA graphics card. TabPFN-3.5 is free and runs on your computer. Accept its terms on [Hugging Face](https://huggingface.co/Prior-Labs/tabpfn_3_5) first.

```bash
git clone https://github.com/tmacleod/tabpfn_advent_day17 && cd tabpfn_advent_day17
pip install -r requirements.txt
python play.py --rink 3 --change      # the match in the film
python play.py --rink 8               # a rink of your own
```

## How good is it?

100 rinks it had never seen, 10 buttons on each. [The rules were written first](PROTOCOL2.md).

![Typical miss after five practice stones, for each method](docs/who_stops_closest.png)

| After five practice stones | Typical miss (median) | Within 5 cm |
|---|---:|---:|
| Perfect knowledge of the ice (only the arm's wobble is left) | 2.0 cm | 92% |
| TabPFN-4, hosted | 2.3 cm | 85% |
| **TabPFN-3.5, on your computer: drives the robot** | **2.4 cm** | **82%** |
| Physics that is told the ice is patchy, 63 numbers fitted | 2.4 cm | 84% |
| Ridge regression, given the simple physics fit too | 2.5 cm | 85% |
| CatBoost, same information as TabPFN | 2.7 cm | 79% |
| Simple physics: one friction, one tilt | 3.7 cm | 64% |
| Ridge regression, same information as TabPFN | 3.8 cm | 63% |
| Repeat the practice stone that came closest | 8.0 cm | 26% |

- **It doesn't beat good physics. It matches it, without any.** A physicist who knew exactly how this ice is made does just as well. So does ridge regression, once it is handed a physics fit.
- **It rarely goes badly wrong.** Its worst stone of 1,000 missed by 17 cm. The patchy physics model, just as good typically, missed by more than 20 cm ten times, and once by 67. (We noticed this afterwards; we hadn't planned to test it.)
- **It needs little experience.** With 25 earlier rinks TabPFN misses by 2.7 cm and CatBoost by 4.0. By 50 rinks TabPFN has stopped improving. CatBoost is still catching up at 200.
- **It really reads today's ice.** Give it another rink's practice stones and the typical miss goes from 2.4 to 17.8 cm.

![Typical miss against the number of earlier rinks](docs/few_rinks.png)

## When the ice changes

In 100 matches we swapped the rink without telling the robot. It noticed within two shots in 92. The first stone on the new ice missed by 18 cm; after five new practice stones it was back to 2.6. In 100 matches where nothing changed, it raised a false alarm in 11.

![Typical miss before and after the ice changes](docs/ice_changes.png)

## Where it doesn't help

- **Without earlier rinks it is useless.** With only five practice stones and nothing else, it missed by 9 cm in our first test, worse than ridge regression.
- **We expected a win on "pebbled" ice and didn't get one.** On real curling ice, friction grows as the stone slows. We gave the learned methods 200 such rinks and left the physics with its textbook equation. TabPFN missed by 2.7 cm, the patchy physics by 2.9, ridge with a physics fit by 2.7: too close to call. The patchy model absorbs the difference.
- **TabPFN-4 is only slightly better here:** 2.3 against 2.4 cm after five stones, level after ten. The tables are small, and the arm's wobble sets the limit.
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
python sim/swap.py; python sim/mixup.py
for i in 0 1 2 3 4; do python sim/floor.py $i; done; python sim/floor.py score
TABPFN_TOKEN=... python sim/hosted.py final --go && python sim/score_hosted.py                    # needs: pip install tabpfn-client
```

[Round one](PROTOCOL.md) used 20 other rinks: `sim/gen.py test`, `sim/physics.py test`, `sim/evaluate.py test`.

</details>

## Credits

[Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) (MIT) and [MuJoCo](https://mujoco.org). Code: Apache 2.0. Friction on pebbled ice follows A. R. Penner, *The physics of sliding cylinders and curling rocks* (2001).

**The film:** every stone is a recorded throw, and the match is the first one we ran. The narrator is [computer-made](video/voice.py) with Qwen3-TTS from a written description, not a real person's voice. Music: [*The Skaters' Waltz*](https://commons.wikimedia.org/wiki/File:Schlittschuhl%C3%A4ufer_ZS_V78-0129.wav), a phonograph cylinder from the National Library of Sweden (CC0).

Built with Claude Code. Four AI models reviewed the plan; several of their checks are in the results.
