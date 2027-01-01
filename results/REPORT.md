# Results, rebuilt by make_report.py


## Plain ice: 100 unseen rinks, 10 buttons each

| | Median miss, 5 stones | Within 5 cm | TabPFN-3.5 against it | Median miss, 10 stones | Within 5 cm | TabPFN-3.5 against it |
|---|---|---|---|---|---|---|
| TabPFN-4, hosted | 2.3 cm | 85% | +8% [+1, +15] | 2.1 cm | 88% | +3% [-3, +9] |
| TabPFN-3.5, on your computer (drives the robot) | 2.4 cm | 82% |  | 2.2 cm | 86% |  |
| Perfect knowledge of the ice | 2.0 cm | 92% |  | 2.0 cm | 92% |  |
| Physics, told the ice is patchy (63 numbers fitted) | 2.4 cm | 84% | +2% [-6, +9] | 2.1 cm | 88% | +2% [-3, +7] |
| Ridge regression + physics fit | 2.5 cm | 85% | -1% [-8, +7] | 2.3 cm | 86% | -6% [-12, -1] |
| CatBoost + physics fit | 2.6 cm | 80% | -6% [-15, +0] | 2.5 cm | 81% | -15% [-22, -9] |
| CatBoost | 2.7 cm | 79% | -9% [-17, -1] | 2.7 cm | 80% | -21% [-27, -13] |
| Physics: one friction, one tilt | 3.7 cm | 64% | -33% [-41, -25] | 3.4 cm | 65% | -36% [-43, -27] |
| Ridge regression | 3.8 cm | 63% | -35% [-41, -29] | 3.6 cm | 66% | -41% [-45, -35] |
| Ridge regression, practice stones only | 5.0 cm | 50% | -51% [-58, -46] | 3.9 cm | 60% | -45% [-50, -41] |
| Repeat the nearest practice stone | 8.0 cm | 26% | -69% [-72, -67] | 5.8 cm | 43% | -63% [-65, -60] |
| Luckiest of the 420 shots | 1.0 cm | 100% |  | 1.0 cm | 100% |  |

## Pebbled ice: 100 unseen rinks, 10 buttons each

| | Median miss, 5 stones | Within 5 cm | TabPFN-3.5 against it | Median miss, 10 stones | Within 5 cm | TabPFN-3.5 against it |
|---|---|---|---|---|---|---|
| TabPFN-3.5, on your computer (drives the robot) | 2.7 cm | 75% |  | 2.5 cm | 80% |  |
| Physics, told the ice is patchy (63 numbers fitted) | 2.9 cm | 74% | -4% [-11, +3] | 2.6 cm | 80% | -3% [-10, +5] |
| Physics, told about patches and the curling law | 2.9 cm | 75% | -4% [-10, +4] | 2.5 cm | 79% | -3% [-9, +4] |
| Ridge regression + physics fit | 2.7 cm | 75% | +2% [-4, +8] | 2.6 cm | 81% | -6% [-12, -0] |
| CatBoost + physics fit | 2.8 cm | 74% | -3% [-10, +5] | 2.9 cm | 75% | -15% [-20, -8] |
| CatBoost | 2.9 cm | 73% | -6% [-15, +1] | 2.9 cm | 74% | -14% [-22, -8] |
| Physics: one friction, one tilt | 4.4 cm | 55% | -37% [-46, -26] | 4.2 cm | 57% | -41% [-49, -32] |
| Ridge regression | 4.3 cm | 57% | -36% [-41, -28] | 4.2 cm | 57% | -42% [-47, -34] |
| Ridge regression, practice stones only | 5.7 cm | 46% | -52% [-57, -45] | 4.5 cm | 55% | -45% [-50, -38] |
| Repeat the nearest practice stone | 8.8 cm | 23% | -69% [-71, -66] | 6.3 cm | 37% | -61% [-64, -58] |
| Luckiest of the 420 shots | 1.1 cm | 100% |  | 1.1 cm | 100% |  |

Negative: TabPFN-3.5 is closer. Brackets: 95% interval from resampling whole rinks. TabPFN-3.5's 80% ranges held the true stop 83%, 85% of the time (along, across).

## Fewer earlier rinks (plain ice, 5 stones, median miss in cm)

| | 10 rinks | 25 rinks | 50 rinks | 100 rinks | 200 rinks |
|---|---|---|---|---|---|
| TabPFN-3.5 | 3.4 | 2.7 | 2.4 | 2.4 | 2.4 |
| CatBoost | 6.4 | 4.0 | 3.4 | 2.9 | 2.7 |
| *TabPFN-3.5 against it* | -47% [-56, -39] | -33% [-40, -25] | -28% [-34, -21] | -18% [-24, -10] | -9% [-17, -1] |
| Ridge | 4.3 | 3.7 | 3.7 | 3.8 | 3.8 |
| *TabPFN-3.5 against it* | -19% [-29, -11] | -27% [-35, -19] | -33% [-39, -28] | -36% [-41, -29] | -35% [-41, -29] |
| Ridge + physics | 3.8 | 2.5 | 2.5 | 2.4 | 2.5 |
| *TabPFN-3.5 against it* | -9% [-17, -0] | +7% [-3, +14] | -3% [-10, +5] | -0% [-6, +8] | -1% [-8, +7] |

## Does it read today's ice?

Own rink's practice stones: 2.4 cm. Another rink's: 17.8 cm.

## The ice changes mid-match (100 matches with a swap, 100 without)

| | Noticed within two shots | False alarms per unchanged match | Typical miss before | First shot on the new ice | After new practice | From the third shot on, all matches |
|---|---|---|---|---|---|---|
| TabPFN, its own range for each shot | 92% | 11% | 2.5 cm | 18.2 cm | 2.6 cm | 2.7 cm |
| TabPFN, one fixed range | 93% | 17% | 2.5 cm | 18.2 cm | 2.6 cm | 2.7 cm |
| Ridge, one fixed range | 85% | 17% | 3.6 cm | 17.5 cm | 4.2 cm | 4.5 cm |

Without the alarm, TabPFN still misses by 17.9 cm from the third shot on.

## Twenty live matches: three shots, a swap, three shots

Misses in cm; * means the robot raised the alarm. Buttons are drawn blindly, so some are out of reach. Noticed within two shots: 18 of 20. Medians: before 3.2, first after the swap 25.9, after new practice 5.0.

| Match | Before | After the swap |
|---|---|---|
| 1 | 2.4, 10.9, 5.8 | 42.4\*, 7.2, 4.4 |
| 2 (filmed) | 2.1, 4.9, 3.0 | 31.8\*, 6.6, 3.3 |
| 3 | 9.5, 2.2, 5.6 | 24.9, 16.8, 31.1 |
| 4 | 0.6, 1.1, 1.7 | 67.4\*, 3.4, 1.9 |
| 5 | 3.4, 4.4, 6.2 | 15.2\*, 9.2, 6.5 |
| 6 | 2.4, 27.2, 5.9 | 27.9, 11.7, 5.9 |
| 7 | 4.3, 1.0, 11.3 | 47.1\*, 5.1, 31.3 |
| 8 | 2.5\*, 2.4, 3.4 | 7.9\*, 5.3, 2.7 |
| 9 | 7.4, 2.4, 2.2 | 19.1, 24.6\*, 0.7 |
| 10 | 5.9, 1.4, 2.2 | 26.9\*, 1.5, 8.5 |
| 11 | 4.4, 5.9, 2.8 | 34.7\*, 1.7, 28.3 |
| 12 | 1.4, 3.5, 3.7 | 135.1\*, 5.5, 6.7 |
| 13 | 4.4, 1.3, 2.7 | 50.3\*, 32.8, 35.8 |
| 14 | 6.5, 4.3, 4.1 | 10.7\*, 1.4, 3.8 |
| 15 | 4.1, 2.3, 0.6 | 21.5\*, 5.6, 2.8 |
| 16 | 1.6, 3.6, 2.1 | 65.4\*, 3.6, 2.8 |
| 17 | 0.8, 2.0, 1.1 | 14.5\*, 2.6, 4.1 |
| 18 | 4.4, 1.4, 4.9 | 10.8\*, 1.4, 0.8 |
| 19 | 4.3, 6.3, 1.4 | 13.9\*, 6.5, 5.5 |
| 20 | 2.2, 8.1, 0.6 | 24.6\*, 15.6, 7.3 |

## Checks asked for by reviewers, five stones, plain ice

Buttons chosen without looking at the scored throws: TabPFN-3.5, on your computer (drives the robot) 2.4 cm; Ridge regression 3.4 cm; Ridge regression + physics fit 2.5 cm; TabPFN-4, hosted 2.2 cm; Physics: one friction, one tilt 3.6 cm; Physics, told the ice is patchy (63 numbers fitted) 2.3 cm.

CatBoost as two separate models, tuned at each size: 10 rinks 6.5 cm; 25 rinks 4.0 cm; 50 rinks 3.4 cm; 100 rinks 3.2 cm; 200 rinks 2.6 cm.

## Round one (PROTOCOL.md): 20 other rinks, 10 buttons each

| | 5 stones | within 5 cm | 10 stones | within 5 cm |
|---|---|---|---|---|
| TabPFN-3.5 | 2.5 cm | 88% | 2.2 cm | 86% |
| TabPFN-3.5, practice stones only, no earlier rinks | 9.1 cm | 21% | 4.0 cm | 63% |
| Ridge regression, practice stones only | 4.6 cm | 55% | 3.7 cm | 60% |
| Ridge regression | 3.4 cm | 69% | 3.4 cm | 72% |
| Ridge regression + physics fit | 2.6 cm | 84% | 2.4 cm | 82% |
| Physics: one friction, one tilt | 3.8 cm | 64% | 3.6 cm | 64% |
| Physics, told the ice is patchy (63 numbers fitted) | 2.7 cm | 84% | 2.2 cm | 90% |

## Bad misses after five stones (looked at afterwards, not planned)

| | over 10 cm | over 20 cm | worst |
|---|---|---|---|
| TabPFN-3.5, on your computer (drives the robot) | 15 of 1,000 | 0 | 17 cm |
| TabPFN-4, hosted | 23 of 1,000 | 0 | 18 cm |
| Physics, told the ice is patchy (63 numbers fitted) | 23 of 1,000 | 10 | 67 cm |
| Ridge regression + physics fit | 11 of 1,000 | 0 | 18 cm |
| CatBoost | 34 of 1,000 | 0 | 18 cm |
| Physics: one friction, one tilt | 110 of 1,000 | 4 | 23 cm |
| Ridge regression | 84 of 1,000 | 0 | 19 cm |

All ten of the patchy physics model's misses over 20 cm are on one rink.
