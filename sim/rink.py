"""Robot curling on bad ice: the real Fetch arm from Gymnasium-Robotics' FetchSlide, on a longer
sheet whose friction changes from place to place and which may be tilted.

The ice is real inside the simulator: friction is set from the puck's position every 5 physics
steps (10 ms, at most ~1.5 cm of travel) and tilt is a rotated gravity vector.
"""
import os
import numpy as np
import mujoco
from gymnasium_robotics.envs.fetch.fetch_env import MujocoFetchEnv

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fetch", "slide.xml")
if not os.path.exists(XML.replace("slide", "film")):
    import set_dressing  # noqa: F401  builds the rink from the installed simulator
G = 9.81
START = np.array([1.22, 0.75])   # where the puck waits
Z_PUSH = 0.425                    # gripper height while pushing
GX = np.linspace(1.2, 4.5, 34)   # friction map grid, metres
GY = np.linspace(-0.55, 2.05, 27)


class Rink:
    """One sheet of ice. mu0: average friction. tilt: slope in x and y. patch: sd of log-friction."""
    def __init__(self, seed, patch=0.35, scale=0.30, mu_med=0.05, mu_sd=0.25, tilt_sd=0.006, pebbled=False):
        # pebbled: like real curling ice, friction grows as the stone slows, ~ 1/sqrt(speed) (Penner 2001); equal to the map at 0.5 m/s
        self.pebbled = pebbled
        r = np.random.default_rng(seed)
        self.mu0 = mu_med * np.exp(mu_sd * np.clip(r.standard_normal(), -2, 2))
        self.tilt = np.clip(r.normal(0, tilt_sd, 2), -2 * tilt_sd, 2 * tilt_sd)
        X, Y = np.meshgrid(GX, GY, indexing="ij")
        # smooth random field: random Fourier features of a squared-exponential kernel
        n = 300
        w = r.normal(0, 1 / scale, (n, 2)); b = r.uniform(0, 2 * np.pi, n)
        f = np.sqrt(2 / n) * np.cos(X[..., None] * w[:, 0] + Y[..., None] * w[:, 1] + b).sum(-1)
        self.field = self.mu0 * np.exp(patch * f)

    def mu(self, x, y):
        i = np.clip((x - GX[0]) / (GX[1] - GX[0]), 0, len(GX) - 1.001)
        j = np.clip((y - GY[0]) / (GY[1] - GY[0]), 0, len(GY) - 1.001)
        a, b = int(i), int(j); u, v = i - a, j - b; F = self.field
        return ((1-u)*(1-v)*F[a, b] + u*(1-v)*F[a+1, b] + (1-u)*v*F[a, b+1] + u*v*F[a+1, b+1])


class CurlingEnv(MujocoFetchEnv):
    def __init__(self, xml=XML, **kw):
        self.rink = None; self.tape = None
        super().__init__(model_path=xml, has_object=True, block_gripper=True, n_substeps=20,
                         gripper_extra_height=-0.02, target_in_the_air=False,
                         target_offset=np.array([0.4, 0.0, 0.0]), obj_range=0.1, target_range=0.3,
                         distance_threshold=0.05, reward_type="sparse",
                         initial_qpos={"robot0:slide0": 0.05, "robot0:slide1": 0.48, "robot0:slide2": 0.0,
                                       "object0:joint": [1.7, 1.1, 0.41, 1.0, 0.0, 0.0, 0.0]}, **kw)
        m = self.model
        self.gp = m.geom("object0").id; self.gt = m.geom("table0").id
        # noslip stops MuJoCo's soft friction from letting a resting puck creep down a slope
        m.opt.noslip_iterations = 5
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    def set_rink(self, rink):
        self.rink = rink
        t = rink.tilt
        g = np.array([t[0], t[1], -1.0]); self.model.opt.gravity[:] = G * g / np.linalg.norm(g)

    def puck(self):
        return self.data.joint("object0:joint").qpos[:2].copy()

    def puck_v(self):
        return self.data.joint("object0:joint").qvel[:2].copy()

    def _mujoco_step(self, action):
        if self.rink is None:
            return super()._mujoco_step(action)
        for _ in range(4):
            p = self.data.joint("object0:joint").qpos
            mu = self.rink.mu(p[0], p[1])
            if self.rink.pebbled: mu *= (max(np.linalg.norm(self.puck_v()), .05) / .5) ** -.5
            self.model.geom_friction[self.gp, 0] = mu
            self.model.geom_friction[self.gt, 0] = mu
            mujoco.mj_step(self.model, self.data, nstep=5)
            if self.tape is not None: self.tape.append(self.data.qpos.copy())      # every 10 ms, for the film

    def grip(self):
        return self._utils.get_site_xpos(self.model, self.data, "robot0:grip")[:2].copy()

    def _dz(self):
        z = self._utils.get_site_xpos(self.model, self.data, "robot0:grip")[2]
        return np.clip((Z_PUSH - z) / 0.05, -1, 1)

    def shot(self, angle_deg, power, trace=False, back=0.09, stroke=0.30, tmax=300):
        """Slide the puck. angle in degrees, power in (0,1]. Returns where it stops, plus launch speed."""
        self.reset(seed=0)
        j = self.data.joint("object0:joint")
        th = np.deg2rad(angle_deg); d = np.array([np.cos(th), np.sin(th)])
        j.qpos[:] = [3.5, 1.9, 0.42, 1, 0, 0, 0]; j.qvel[:] = 0     # out of the way
        begin = START - back * d
        for _ in range(60):
            e = begin - self.grip()
            self.step(np.r_[np.clip(e / 0.05, -1, 1), self._dz(), 0])
        j.qpos[:] = [*START, 0.42, 1, 0, 0, 0]; j.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        path, vmax, launch = [], 0., None
        pushing = True
        for k in range(tmax):
            if pushing:
                rel = self.grip() - begin
                along, side = rel @ d, d[0] * rel[1] - d[1] * rel[0]
                if along > stroke or k >= 30: pushing = False
            a = power * d - (4 * side * np.array([-d[1], d[0]])) if pushing else np.zeros(2)
            self.step(np.r_[np.clip(a, -1, 1), self._dz(), 0])
            v = self.puck_v(); s = np.linalg.norm(v)
            if s > vmax: vmax, launch = s, np.r_[self.puck(), v]
            if trace: path.append(np.r_[self.puck(), self.grip()])
            if not pushing and s < 0.003: break
        p = self.data.joint("object0:joint").qpos
        out = dict(x=p[0], y=p[1], z=p[2], launch=launch, steps=k + 1, still=s < 0.003)
        if trace: out["path"] = np.array(path)
        return out
