import numpy as np, physics as p
# launch table + point physics must reproduce the simulator on even, flat ice; and the fit must recover known ice
L = p.LAUNCH(p.cmd); e = np.linalg.norm(p.slide(np.zeros((1, 3)), L, False)[0] - p.out[:, :2], axis=1)
print("even flat ice: median / max gap physics vs simulator (m)", np.median(e).round(4), e.max().round(4))
z = np.array([1., -1., 1.5]); Y = p.slide(z[None], L[:200:20], False)[0]; print("recover", z, "->", p.fit(L[:200:20], Y, False, .005).round(2))
