"""The ice does what we say it does. About 20 seconds, no graphics card."""
import os, sys
if sys.platform == "linux": os.environ.setdefault("MUJOCO_GL", "egl")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(R, "sim"))
import numpy as np, pytest
from rink import G, XML, CurlingEnv, Rink
@pytest.fixture(scope="module")
def env(): return CurlingEnv()
def even(mu, tilt=(0, 0), pebbled=False):
    r = Rink(0, patch=0, pebbled=pebbled); r.field[:] = mu; r.tilt = np.array(tilt); return r
@pytest.mark.parametrize("mu", [.03, .05, .08])
def test_stopping_distance_matches_the_textbook(env, mu):
    env.set_rink(even(mu)); o = env.shot(0, .9); x, y, vx, vy = o["launch"]; assert o["x"] - x == pytest.approx(vx ** 2 / (2 * mu * G), rel=.03)
def test_pebbled_ice_follows_the_curling_law(env):
    env.set_rink(even(.05, pebbled=True)); o = env.shot(0, 1.); x, y, v, _ = o["launch"]; k = .05 * G
    assert o["x"] - x == pytest.approx((v ** 2.5 - .05 ** 2.5) / 2.5 / (k * .5 ** .5) + .05 ** 2 / 2 / (k * .1 ** -.5), rel=.03)
def test_tilt_bends_the_path_both_ways(env):
    y = []
    for t in (-.01, 0, .01): env.set_rink(even(.05, (0, t))); y.append(env.shot(0, .9)["y"])
    assert y[0] < y[1] - .03 and y[2] > y[1] + .03
def test_patches_are_fair_on_average():
    xs = np.linspace(1.25, 1.9, 30); q = [np.mean([r.mu(x, .75) for x in xs]) / r.mu0 for r in map(Rink, range(300))]; assert np.mean(q) == pytest.approx(np.exp(.35 ** 2 / 2), abs=.06)
def test_same_shot_same_result_and_the_film_set_changes_nothing(env):
    f = CurlingEnv(xml=XML.replace("slide.xml", "film.xml")); r = Rink(5)
    for e in (env, f): e.set_rink(r)
    a, b, c = env.shot(6, .8), env.shot(6, .8), f.shot(6, .8); assert a["x"] == b["x"] == c["x"] and a["y"] == b["y"] == c["y"]
def test_play_picks_the_shot_predicted_nearest_the_button():
    from models import play
    To = np.zeros((1, 13, 2)); To[0, 10:] = [[1, 0], [2, 0], [3, 0]]; k, m = play(To[:, 10:] + .1, To, np.array([[[2.1, .1]]])); assert k[0, 0] == 1 and m[0, 0] == pytest.approx(np.hypot(.1, .1))
def test_practice_never_contains_the_shot_being_predicted():
    from models import table
    c = np.arange(2 * 40 * 2, dtype=float).reshape(2, 40, 2); o = c + 1000; X, Y, g, Q = table((c, o, {}), (c, o, {}), 5)
    assert len(X) == 2 * 35 and not any(np.isin(y, x[2:]).any() for x, y in zip(X, Y)) and (X[0, 2:] == o[0, :5].ravel()).all()
