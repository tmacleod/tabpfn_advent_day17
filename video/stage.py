"""Draw one picture of the match: the recorded arm and stone, plus marks laid on the ice. Used by film.py."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
import rink as rk
W, H = 1920, 1080
FONT = os.path.join(HERE, "..", "..", "video_tools", "fonts", "Fredoka.ttf")
BLUE, ORANGE, AQUA, YELLOW, RED = (37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (210, 33, 38)
_f = {}
def font(size, weight=600):
    if (size, weight) not in _f:
        f = ImageFont.truetype(FONT, size)
        try: f.set_variation_by_axes([weight, 100][:len(f.get_variation_axes())])
        except Exception: pass
        _f[size, weight] = f
    return _f[size, weight]
def ease(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


class Stage:
    def __init__(self):
        self.env = rk.CurlingEnv(xml=rk.XML.replace("slide.xml", "film.xml")); m = self.m = self.env.model; m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        self.d = self.env.data; self.r = mujoco.Renderer(m, H, W, max_geom=6000); self.cam = mujoco.MjvCamera(); self.house = m.body("house").id; self.adr = m.joint("object0:joint").qposadr[0]
    def pose(self, tape, t):
        """The recorded position at t seconds into a throw (100 pictures a second, blended)."""
        x = np.clip(t * 100, 0, len(tape) - 1); i = int(x); j = min(i + 1, len(tape) - 1); self.d.qpos[:] = tape[i] * (1 - (x - i)) + tape[j] * (x - i)
    def hide_stone(self): self.d.qpos[self.adr:self.adr + 3] = 9, 9, -5
    def draw(self, look, dist, az, el, button=None, marks=()):
        """marks: (kind, x, y, size, rgba[, height]) with kind disc, ring or tile."""
        self.m.body_pos[self.house][:2] = button if button is not None else (9, 9); mujoco.mj_forward(self.m, self.d)
        self.cam.lookat[:] = look; self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az, el; self.r.update_scene(self.d, self.cam); s = self.r.scene
        for n, (kind, x, y, size, rgba, *z) in enumerate(marks):
            g = s.geoms[s.ngeom]; s.ngeom += 1; zz = z[0] if z else .4022
            if kind == "disc": T, sz = mujoco.mjtGeom.mjGEOM_CYLINDER, (size, .0003, 0)
            elif kind == "tile": T, sz = mujoco.mjtGeom.mjGEOM_BOX, (size, size, .0002)
            elif kind == "pin": T, sz = mujoco.mjtGeom.mjGEOM_CAPSULE, (size, .03, 0); zz = .43
            mujoco.mjv_initGeom(g, T, np.array(sz, float), np.array([x, y, zz + n * 1e-7]), np.eye(3).ravel(), np.array(rgba, np.float32)); g.emission = .35; g.specular = 0
        im = self.r.render(); c = s.camera; self.p = (np.array(c[0].pos) + np.array(c[1].pos)) / 2; self.f = np.array(c[0].forward); self.u = np.array(c[0].up); self.sx = np.cross(self.f, self.u); self.k = H / (2 * np.tan(np.deg2rad(self.m.vis.global_.fovy) / 2))
        return Image.fromarray(im)
    def at(self, x, y, z=.4):
        """Where a point on the ice is in the picture."""
        v = np.array([x, y, z]) - self.p; w = v @ self.f; return W / 2 + self.k * (v @ self.sx) / w, H / 2 - self.k * (v @ self.u) / w
def friction_tiles(field, mu0, alpha=.75, step=.05):
    """The hidden ice: blue is slippery, orange is sticky."""
    R = rk.Rink.__new__(rk.Rink); R.field = field; out = []
    for x in np.arange(1.25, 2.75, step):
        for y in np.arange(.30, 1.21, step):
            v = np.clip(np.log(R.mu(x, y) / mu0) / .7, -1, 1); c = np.array(ORANGE if v > 0 else BLUE) / 255.; w = np.array([.95, .97, 1.]); out.append(("tile", x, y, step / 2, (*(w + (c - w) * abs(v)), alpha), .4006))
    return out
def text(im, xy, s, size=44, fill=(255, 255, 255), anchor="mm", box=None, weight=600, pad=(26, 14), alpha=1.0):
    """Words, on a rounded plate if box is a colour."""
    if alpha <= .01: return
    f = font(size, weight); b = ImageDraw.Draw(im).multiline_textbbox(xy, s, font=f, anchor=anchor, spacing=10, align="center"); px, py = pad if box else (4, 4)
    x0, y0 = int(b[0] - px) - 1, int(b[1] - py) - 1; L = Image.new("RGBA", (int(b[2] + px) + 2 - x0, int(b[3] + py) + 2 - y0), (*(box or fill), 0)); d = ImageDraw.Draw(L)
    if box: d.rounded_rectangle((0, 0, L.width - 1, L.height - 1), 18, fill=(*box, int(235 * alpha)))
    M = Image.new("L", L.size, 0); ImageDraw.Draw(M).multiline_text((xy[0] - x0, xy[1] - y0), s, font=f, fill=int(255 * alpha), anchor=anchor, spacing=10, align="center")
    L = Image.alpha_composite(L, Image.merge("RGBA", (*[Image.new("L", L.size, c) for c in fill], M))); im.paste(L, (x0, y0), L)
