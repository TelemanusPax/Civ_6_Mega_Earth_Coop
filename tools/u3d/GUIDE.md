# The older toolkits (kit/, army/, samples/)

**Read `METHOD.md` first: it is the method in force.** These toolkits come from an earlier round that put about 970 units on the game's own skeletons. The user rejected its people (`kit/people.py`, `soldier.py`, `skin.py`,
`wear_*.py`, `cast.py`): people are now made with `real/`. Still in use: firearms (`kit/firearm.py`), blades, bows and shields (`kit/blade.py`), hats (`kit/hats.py`, `kit/headgear.py`). Ships, guns, tanks, planes and horses
are starting points that have to be judged by the new standard. The scope is now 23 units per civilization from Renaissance to Modern (`python ../units/read_units.py`); Atomic units are left out.

They were made for a web gallery next to a historical picture and use **the game's own skeletons and animations**, which needs the installed game: `python index_units.py`, `python artdef.py`, `python machines.py` once per PC.

## What the user wants
- **Realistic, not cartoonish.** Lifelike proportions, detailed clothing, detailed faces, detailed weapons and machines. Do not copy Civ's chunky style.
- At least the quality of the base game, better if possible. The game's figures have 3-4 thousand triangles and flat detail; ours should look like a museum model or a modern strategy game's close-up.
- Each unit must look right for its culture and time. Britain and the USA must be historically exact; for peoples with few pictures, good immersive historical fiction is fine.
- Everything is made here, by code. Nothing is downloaded: no ready-made meshes, textures, fonts or add-ons. Look things up in your own knowledge first; web search for facts is allowed.

## Rules
- Units: **1 = 13.46 cm** (a man of 175 cm is 13 high). `cm(155)` turns centimetres into units. Up is +Z.
- People, ships, planes, tanks and guns face **+X**, their left side is **+Y**. Only the horse faces -Y.
- Ships, planes and tanks are not at man's scale in the game. Keep the length of the game's own model (see `build/u3d/machines.txt` (made by `machines.py`)), but give them **real proportions**.
- Never change anything in the game's folder. Never touch the files `core.py sdf.py mat.py figure.py studio.py look.py inside.py civrig.py` (other builders use them at the same time). If you need something from them, write your own helper in your module and mention it in your report.
- Work only in your own files. Scratch files go to `build/u3d/scratch/<your topic>/`.
- Run Blender only through `look.py`. It queues the jobs of all builders so the PC is not overloaded, and it takes 5 to 30 seconds. Never start Blender yourself, never end processes, never open the Blender window.
- `look.py` may end with a line `NOTE FROM THE LEAD: ...`. The lead of this project writes it there for everybody at work (for example to finish soon because the shared budget is nearly used). Follow it.
- Git: do not commit, do not push, do not change branches.
- Write short code: strong general functions, little text, comments only where something is not obvious. British or American plain English.

## Tools
```
cd tools/u3d
python look.py FILE.py --views hero,left,back --size 640x800 [--anim Name] [--frames 0,20,40] [--target Bone|x,y,z] [--zoom 3] [--ground sea] [--arg key=value]
```
`FILE.py` defines `build()` returning a `Figure`, a list of them, or plain `Part`s (to look at a single piece), and may define `SHOW = dict(ground=..., anim=..., frame=..., view=...)`.
The picture lands in `build/u3d/look/<file name>.png` (or `--out`). **Open it with the Read tool and look at it critically**, then improve. `--target 12,0,5 --zoom 4` shows a detail.
Grounds: grass dry sand mud red stone beach snow ice jungle deck sea river air none.

Reference pictures: `tools/units/ref/<CIV>_<SLOT>.jpg`, facts with `python design_show.py <CIV>_<SLOT>` (name, years, what to build, `stand_in` = the picture shows something similar only).

### `from kit.core import *` (see core.py, 400 lines, read it first)
- `Part`: a mesh in numpy arrays. Chain: `.move(x,y,z) .rot('z',30) .scale(1,-1,1) .aim(a,b) .mirror('y') .both('y') .bend(fn) .push(d) .mat("oak") .skin("Bone") .bevel(w) .subsurf(1) .solid(t) .cut(other) .remesh(v) .decimate(r) .flat()`; add with `+`, or `join([...])` for many (fast).
- Shapes: `box cyl ball lathe tube sweep loft grid body plate path ring rope braid rivets spline_table`.
- `body(stations)` makes streamlined solids (stocks, hulls, fuselages); `plate(outline, thickness)` flat pieces from an outline; `path(points, n)` a smooth line; `grid(P)` a skin over any array of points. All of them have a uv in real lengths.
- **Sharp edges look fake.** Give visible hard parts a small `.bevel()` (0.01-0.04 at man's scale; larger on ships in proportion).

### `from kit.sdf import Sculpt`
Soft sculpting with distance fields for bodies, animals, figureheads: `s = Sculpt(sym=True); s.ball(c, r); s.cap(a, b, ra, rb, k=.2); s.ell(c, radii, R=rot('y', 20)); s.line(points, radii); s.cut("ell", ...); part = s.mesh(h=.05)`; `k` = softness of the blend.

### Materials (mat.py): a text on every Part
`"wool #7a1f22" "linen #cfc4a8 dirt=.4" "leather #4a2f1c wear=.6" "steel" "iron" "blued" "brass" "bronze" "oldbronze" "gold" "walnut" "oak" "bamboo" "paint #5a5f4a wear=.5 camo=#3d4a2c,#5a4028 size=2" "wood #6b4a2e planks=.5" "rope" "straw" "bone" "glass" "rust" "picture file=flag.png"` …
Options: `wear dirt rough seed scale`. All kinds are in `mat.KINDS`. `mat.define("name", "wool #...")` or `mat.define("name", fn)` with `fn(name) -> material` built with `mat.Net` for your own patterns (stripes, camouflage, tartan, planks). Colours are screen colours.
For ships, planes and tanks the texture patterns must be scaled to the model: use `scale=` (e.g. a ship of 60 units that is 60 m long needs patterns about 7 times finer than at man's scale).
Pictures you draw yourself (flags, badges, roundels) go to `tools/u3d/art/<name>.png`, made by a script, shown with `picture file=<name>.png` on a uv from 0 to 1.

### Figure (figure.py)
```python
f = Figure("Hermione", "Frigate", place={"Sail3A": (4, 0, 20)})   # name, the game model whose skeleton is used, new rest places of bones
f.add(part, "hull", "Body")        # label, bone. Or give part.w = {bone: weights} for soft parts
f.show = dict(ground="sea", anim="Frigate_IdleA")
return f
```
- `rig(name)["skeletons"][0]` has `names, parent, world`. `f.anims` lists the animations. `build/u3d/machines.txt` (made by `machines.py`) lists every machine's bones with places, its size, its animations and which bones move.
- A moving part (turret, wheel, propeller, sail, gun barrel) must be bound to the game's bone for it, and that bone must be placed (`place=`) at the part's pivot, so the game's animation turns it correctly. Check it with `--anim X --frames 0,10,20`.
- Use as many of the game's bones as make sense. Bones without a part are fine. Do not invent new bones unless really needed.

## Quality bar (a reviewer checks this)
1. Shape: real proportions and the silhouette of the historical type; recognisable at a glance next to the picture.
2. Detail: what a model maker would add. Thickness, seams, rims, fittings, ropes, rivets, straps, wear. No bare boxes, no floating or cutting parts, nothing paper-thin.
3. Material: believable colour and gloss, dirt and wear where they belong, patterns at the right scale.
4. Rig: moving parts turn round the right pivot; nothing tears in the animation.
5. Size: 15 000 - 120 000 triangles per model; build time under 40 seconds.
