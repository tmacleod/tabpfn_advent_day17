# Day-one test: rules fixed before any shots were scored (Dec 31, 2026)

**Question:** after 5 to 10 practice shots on ice it has never seen, does TabPFN's choice of shot finish
at least 20% closer to the button than both ridge's and fitted physics'?

- **Simulator:** the Fetch arm from Gymnasium-Robotics FetchSlide, sheet lengthened to 3.8 m. Hidden per rink:
  average friction (median 0.05, log-sd 0.25), tilt (sd 0.6% in each direction), friction patches
  (log-sd 0.35, about 30 cm across). Not tuned after seeing any model's score.
- **Shot:** aim -15 to 15 degrees, power 0.45 to 1.0. The arm adds its own error: 0.3 degrees, 1% power.
- **What the robot sees:** only where each stone stops. No friction readings, no tracking along the way.
- **Practice:** the same 10 commanded shots on every rink; "5 shots" is the first five.
- **Earlier rinks:** 200 rinks, 10 practice + 30 random shots each. Every learned model may use them.
- **Final shot:** one of the same 420 aim/power pairs for every model: the one predicted to stop nearest the
  button. Its miss is the distance in the simulator. 20 unseen rinks x 10 buttons = 200 final shots.
  Buttons are random in x 1.5-2.1, y 0.67-0.83 m; redrawn if no shot on that rink can stop within 3 cm.
- **Ridge:** (a) quadratic, practice shots only; (b) quadratic in the shot, interacting with the practice results,
  trained on earlier rinks; (c) = b plus the physics fit. TabPFN must beat whichever does best on the test.
- **Physics:** sliding point with one friction and a 2-D tilt, fitted to the practice shots, given the true
  spread of friction and tilt as its prior and a launch table measured on known ice.
- **TabPFN (local 3.5, free):** (a), (b), (c) get exactly ridge's information. The variant is picked on 20
  separate development rinks, never on the test rinks.
- **PASS:** median miss at least 20% below both rivals at 5 AND at 10 shots. One of the two only: BORDERLINE.
  Neither: FAIL.
- **Also reported, not part of the gate:** nearest practice shot; best possible shot; a stronger physics fit that
  knows the ice is patchy (the question a reviewer will ask); 95% bootstrap intervals over rinks.

**Locked before scoring the test rinks:** tabpfn_b (lowest average of the 5- and 10-shot median misses on the development rinks: tabpfn_a 6.38 cm, tabpfn_b 1.99 cm, tabpfn_c 2.02 cm).
