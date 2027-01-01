"""Build the rink from Gymnasium-Robotics' own FetchSlide files: a longer sheet (slide.xml), and the film set (film.xml), which has
the same physics but looks like curling. Everything added for looks has no mass and touches nothing. Runs by itself on first use."""
import os, re, shutil
import gymnasium_robotics
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(gymnasium_robotics.__file__), "envs", "assets"); OUT = os.path.join(HERE, "assets")
for a, b in (("fetch", "fetch"), (os.path.join("stls", "fetch"), os.path.join("stls", "fetch")), ("textures", "textures")): shutil.copytree(os.path.join(SRC, a), os.path.join(OUT, b), dirs_exist_ok=True)
D = os.path.join(OUT, "fetch")
with open(os.path.join(D, "slide.xml")) as f: s = f.read()
n = s.replace('pos="1.32441906 0.75018422 0.2"', 'pos="2.60 0.75018422 0.2"').replace('size="0.625 0.45 0.2"', 'size="1.90 1.30 0.2"')   # the sheet: 3.8 m long, 2.6 m wide
assert n != s and "1.90 1.30" in n and "2.60 0.75" in n, "FetchSlide's files have changed"
with open(os.path.join(D, "slide.xml"), "w") as f: f.write(n)
rd = lambda f: open(os.path.join(D, f)).read()
V = 'contype="0" conaffinity="0" mass="0" group="1"'
def disc(n, x, y, z, r, c, h=.0004): return f'<geom name="{n}" type="cylinder" pos="{x} {y} {z}" size="{r} {h}" rgba="{c}" {V}/>'
s = rd("slide.xml")
# house: rings around a button that the film moves (model.body_pos), 0.30 m across like a small curling house
house = '<body name="house" pos="1.9 0.75 0.4">' + disc("ring1", 0, 0, .0003, .150, ".10 .32 .66 1") + disc("ring2", 0, 0, .0007, .105, ".96 .97 .99 1") + disc("ring3", 0, 0, .0011, .060, ".82 .13 .15 1") + disc("ring4", 0, 0, .0015, .022, ".97 .97 .99 1") + "</body>"
lines = f'<geom name="centre" type="box" pos="2.85 0.75 0.4001" size="1.6 .002 .0002" rgba=".25 .35 .5 .55" {V}/><geom name="hog" type="box" pos="1.42 0.75 0.4001" size=".006 1.3 .0002" rgba=".75 .15 .15 .8" {V}/>'
s = s.replace('<include file="robot.xml">', lines + house + '<include file="robot_film.xml">').replace("shared.xml", "shared_film.xml")
s = s.replace('material="table_mat"', 'material="ice_mat"')
handle = f'<geom name="stone_band" type="cylinder" size=".0254 .006" rgba=".80 .81 .84 1" {V}/><geom name="stone_cap" type="cylinder" pos="0 0 .0205" size=".0175 .0022" rgba=".85 .12 .12 1" {V}/><geom name="stone_post" type="capsule" fromto="-.009 0 .022 -.009 0 .031" size=".0028" rgba=".85 .12 .12 1" {V}/><geom name="stone_grip" type="capsule" fromto="-.009 0 .032 .013 0 .032" size=".0032" rgba=".85 .12 .12 1" {V}/>'
s = s.replace('material="puck_mat"', 'material="stone_mat"'); s = s.replace('<site name="object0" pos="0 0 0" size="0.02 0.02 0.02" rgba="1 0 0 1"', handle + '<site name="object0" pos="0 0 0" size="0.001 0.001 0.001" rgba="1 0 0 0"')
s = s.replace('size="0.02 0.02 0.02" rgba="1 0 0 1" type="sphere"></site>\n\t\t</body>\n\n\t\t', 'size="0.001 0.001 0.001" rgba="1 0 0 0" type="sphere"></site>\n\t\t</body>\n\n\t\t', 1)
s = re.sub(r'<light .*?</light>', '<light directional="true" ambient=".22 .23 .26" diffuse=".46 .46 .46" specular=".15 .15 .15" castshadow="true" pos="1.5 .2 2" dir=".10 .30 -1" name="light0"></light><light directional="true" ambient="0 0 0" diffuse=".12 .13 .16" specular="0 0 0" castshadow="false" pos="3 3 4" dir="-.4 -.5 -1" name="light1"></light>', s, flags=re.S)
s = s.replace('<option timestep', '<visual><quality shadowsize="8192" offsamples="8"/><global offwidth="1920" offheight="1080"/><map shadowclip="1.2" znear="0.01"/><headlight ambient=".08 .08 .08" diffuse=".10 .10 .10" specular="0 0 0"/></visual>\n\t<option timestep')
h = rd("shared.xml"); h = re.sub(r'<texture type="skybox".*?</texture>', '<texture type="skybox" builtin="gradient" rgb1=".10 .15 .25" rgb2=".03 .05 .10" width="256" height="256"></texture><texture name="ice_tex" type="2d" builtin="flat" rgb1=".90 .95 .99" rgb2=".90 .95 .99" width="1024" height="700"></texture>', h, flags=re.S)
h = h.replace('<material name="floor_mat"', '<material name="ice_mat" texture="ice_tex" specular=".6" shininess=".8" reflectance=".12"></material><material name="stone_mat" specular=".5" shininess=".7" rgba=".42 .43 .46 1"></material><material name="floor_mat"').replace('reflectance="0" rgba="0.2 0.2 0.2 1"></material>', 'reflectance="0" rgba="0.08 0.11 0.17 1"></material>', 1)
r = rd("robot.xml"); m = re.search(r'<body mocap="true" name="robot0:mocap".*?</body>', r, re.S); r = r.replace(m[0], re.sub(r'rgba="[^"]*"', 'rgba="0 0 0 0"', m[0]))
r = re.sub(r'(<site [^>]*rgba=")[^"]*"', r'\g<1>0 0 0 0"', r)
for f, t in (("film.xml", s), ("shared_film.xml", h), ("robot_film.xml", r)): open(os.path.join(D, f), "w").write(t)
