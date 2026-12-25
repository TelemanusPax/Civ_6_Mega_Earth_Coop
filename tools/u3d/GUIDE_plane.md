# Aeroplanes 1914-1965: kit/plane.py (+ kit/livery.py for paint)

`from kit.plane import *` gives everything here, core.py and the drawing tools. Samples: `samples/fi_spitfire.py`, `bi_camel.py`, `bm_lancaster.py`, `fi_mig17.py`.

**Space.** You build in REAL METRES: x forward, nose tip at x = 0 (all behind is negative), y to the left, z up from the thrust line. `Plane` turns that into the game's size, places the bones and paints the skin. Take real three-view numbers (length, span, chords, stations); that is what makes a type recognisable.

```python
from kit.plane import *
def build():
    P = Plane("Yak", "FighterA", length=8.49)                          # rigs: BiplaneA, FighterA (also jets), Bomber
    P.scheme(top="#5d6672", camo=[("#3f464f", bands(1.8, 60, .5, 2))], under="#8ba3b4", low=.24, dirt=.4, wear=.3)
    P.fuselage([(-.5, .30, -.34, .32), (-1.2, .42, -.52, .42, -.05, 2.2, 2.4), (-3.0, .45, -.62, .50, -.1), (-4.2, .43, -.55, .66, -.05, 1.9, 2.2), (-6.5, .22, -.2, .40, .12), (-8.2, .04, .03, .26, .15)])
    P.wing("wing", [(0, -2.0, 2.25, -.46, 1), (4.3, -2.35, 1.15, -.02, -1)], foil=("23014", "23010"), tip=.45, flaps=[("aileron", 2.9, 4.4, .74, 0)])
    P.wing("tail", [(0, -7.25, 1.1, .25), (1.7, -7.5, .75, .25)], foil="0009", tip=.35, flaps=[("elevator", .1, 1.7, .55, 0)])
    P.fin("fin", [(.2, -7.0, 1.55), (.6, -7.4, 1.2), (1.35, -7.75, .75)], tip=.3, flaps=[("rudder", .2, 1.35, (-8.05, -8.05), 0, "Rudder")])
    P.fillet("wing", (.03, .25), tail=.45, rise=.08); P.fillet("tail", (.02, .05)); P.fillet("fin", (.08, .05))
    P.panels("fuselage", [-.5, -1.1, -2.0, -3.0, -3.9, -4.8, -5.6, -6.4, -7.2, -8.0], [0, .25, .5, .75, 1])
    for s in ("top", "bot"): P.panels("wing." + s, [.6, 1.4, 2.2, 2.9, 3.7, 4.4], [0, .25, .5, .74, 1])
    P.mark("soviet_kremlin", "fuselage", x=-5.6, z=.12, size=.7); P.mark("soviet", "wing.bot", y=3.4, c=.45, size=1.0)
    P.mark(text("18", "#d8d5c8"), "fuselage", x=-4.75, z=.12, size=.5)
    P.prop(-.3, d=3.0, blades=3, spinner=(.6, .42, .2, .75), color="#8e2a24", chord=.13)
    P.exhausts(6, -.95, .16, .06); P.smoke("fuselage", -1.9, .5, 2)
    P.cockpit(-4.1, -3.2, .28, floor=-.36, seat_at=(-3.8, 0), crew="soviet")
    g = P.canopy([(-3.4, .27, 0, .86, .5), (-3.8, .29, 0, .90, .5), (-4.2, .28, 0, .86, .5)], .45, -4.15, -3.45)
    P.add(windscreen((-3.05, .14, .48), [(-3.15, .20, .46), (-3.42, .28, .44)], (g, -3.44), .11, sill=.44), "canopy")
    P.gear((-2.3, 1.3, -.42), 1.25, .60, .16, fold="in", door=[(-.12, 0), (.13, 0), (.15, -.8), (0, -1.05), (-.13, -.8)], well=("wing", .012))
    P.tail_wheel(-7.6)
    return P.done()
SHOW = dict(ground="air", anim="Fighter_IdleA")
```

## Plane methods
`Plane(name, rig, length, res=None, seed=0, nose=None, size=1)`; `P.add(part, label, bone=None, both=False)` own part in metres; `P.bone(name, x, y, z)`; `P.cut(surface, closed_part)`; `P.done(**show)`.

**Shape**
| | |
|---|---|
| `P.fuselage(rows)`, `P.hull(key, rows, y=0, both=False, caps=(rear, front), bone=None)` | rows `(x, half width, z bottom, z top[, z of widest place, squareness above, below])`; squareness 2 ellipse, 1.5 ridge, 4 box. `hull` for nacelles, cowlings, booms, tanks. Returns `Hull`: `.top(x) .bottom(x) .half(x, z) .at(x, z, side) .surf(x, b)` |
| `P.wing(key, rows, foil, flaps, both=True, ...)` | rows `(y, x of leading edge, chord[, z, twist])` root to tip: any planform, sweep, gull and dihedral (z). `foil=(root, tip)`: NACA `"2213" "23015" "0009"`, `"lam15"` laminar, `raf15 clarky gott298`. `smooth=True` elliptical outline through the rows; `tip=.5` rounds a straight wing, `tip_k` 2 round .. 4 square; `ribs= sag= scallop=` cloth wings. Paint names: `wing.top.l .top.r .bot.l .bot.r` |
| `P.fin(key, rows, foil, y=0, both=False, flaps)` | upright; rows `(z, x of leading edge, chord[, y])`; `y=, both=True` twin fins. Paint names `fin.l fin.r` |
| flaps | `(name, inner, outer, hinge, degrees up[, bone[, start of the balance horn]])`; hinge = chord fraction or `(x inner, x outer)` |
| `P.fillet(key, r=(front, rear), tail, rise, low)` | wing root fairing; also for tail and fin (dorsal fairing) |
| `P.bulge(surface, u, f, l, w, h)` / `P.patch(surface, u, f, l, w, mat, frame)` | teardrop blister / door, window or plate on a surface |
| `P.mouth(key, lip, depth, inside, rear=False)` | rounded open end: cowling, jet intake, nozzle (make the hull with that cap off) |
| `P.well(key, outline, lo, hi)` | opening in a wing from below |

**Machinery**: `P.prop(x, y, z, bone, both, d=, blades=, spinner=, shape=, chord=, pitch=, hub=)`; `P.exhausts(n, x, step, z, kind=fishtail|round|flame)`; `P.gear(pivot, l, d, w, lean, rake, side, off, fold=in|out|fixed, door, fork, well)`; `P.axle_gear(feet, axle, ...)` old V gear, `spats=`; `P.skid(x)`; `P.tail_wheel(x)`; `P.cockpit(x0, x1, w, floor, seat_at, crew, ...)`; `P.canopy(rows, sill, x0, x1, hoops=, bars=)`.
**Biplanes**: `P.bay(y, inner, c, shape=II|N|I|V|X)` struts with wires between `upper` and `lower`; `P.cabane(feet, c, y)`; `P.cables([(from, to)])`.

**Free parts** (add with `P.add(...)`): `radial(r, n, rows, depth)`, `rotary(r)` (bind to Propeller), `inline(n, l)`, `gun(kind)` mg jacket vickers spandau cannon long heavy lewis, `scoop(l, w, h, core)` radiator or intake, `mast pitot lamp`, `bomb pod rocket`, `pontoon(l, w, h)` float, `spat`, `wheel(d, w, style)` disc spoke dish bolt, `strut wire strip panes glaze windscreen hood pipe rim spin prism`, `pilot(style)` raf usaaf luft ww1 soviet japan jet white, `seat stick dashboard`.

## Paint
Places: `u` = metres along (x of a body, y of a wing, z of a fin), `f` = 0..1 across (0 top line or leading edge, 1 belly or trailing edge). `P.scheme(where=None, top, camo, under, low, wave, soft, finish=paint|metal|cloth, rough, wear, dirt, fade, chip, primer)`; `where` = one surface.
Camouflage patterns: `bands(width, angle, wave, seed)`, `blotches(size)`, `mottle(size, share)` (soft edge), `splinter(size)`, `areas([(x, q), ...])` exact outlines, `cells(colors, size, kind="hex"|"lozenge")` printed cloth.
- `P.panels(where, stations, fractions)` joints and rivets, `P.cloth(where, ribs, along)` fabric, `P.lines(where, runs, screws=)`, `P.hatch(where, u, f, w, h)`, `P.zone(where, "ply"|"metal"|"cloth", color, u0, u1)`.
- `P.mark(art, where, x=, z= | y=, c=, size=height, side=, turn=)`; art = insignia name or `Art`; words read correctly on both sides. `P.band(where, color, u0, u1, f0, f1)` stripes, yellow edges, coloured noses.
- `P.smoke` exhaust soot, `P.leak` oil runs, `P.chips` worn paint.

Drawings: `text("ZD", color, edge=, slant=)`, `Art((color, shape), ...)`, shapes `disc rect poly star cross patee moon union minus moved`, `rings stripes shark eye bombs`.
Insignia: raf_ww1 raf_a raf_a1 raf_b raf_c raf_c1 raf_post raf_flash raf_flash40 saaf saaf_post seac rnzaf us us_1947 us_1942 us_1919 france france_ww1 france_tail belgium german german_1918 german_ww1 german_ww1_field hungary austria_ww1 ottoman turkey turkey_tail soviet soviet_plain soviet_kremlin soviet_yellow japan japan_rim vietnam china spain spain_disc spain_x italy_ww1 india iran ethiopia nigeria ghana bangladesh peru venezuela mexico chile brazil indonesia afghan siam.

## Rig
| Bone | What belongs on it |
|---|---|
| Body (Bomber: planeBody) | everything that does not move (default) |
| Propeller; Bomber propeller_L_01 (inner left) propeller_L_02 (outer left) propeller_R_01 _R_02 | propeller at the hub, set by `P.prop(bone=...)` |
| Rudder | rudder, pivot on its hinge (flaps entry `"Rudder"`); not on Bomber |
| LandingGearLeft/Right, WheelLeft/Right, WheelRear | set by `P.gear`, `P.tail_wheel` |
| gunFront gunTop gunBack (Bomber) | turrets, pivot in the middle of the turret |
| GunLeft/Right WingGunLeft/Right FuelPod, FX_Gun* | muzzles and stores: place them where shots should come out |

Animations: idle `Fighter_IdleA`, `Biplane_IdleA`, `Bomber_IdleA`; attack `*_AttackA`; death `*_Death`; ground `Fighter_IdleGround`, take-off with folding gear `Fighter_Takeoff`, `Fighter_Landing`. The gear must be modelled DOWN; the game folds it.

## Tips
- Compare your picture with a three-view: nose length, cockpit place, fin outline and wing outline make the type.
- Keep `dirt` .35-.45, `wear` .3; look at close-ups with `--target x,y,z --zoom 4` (game units).
- Build time 15-30 s; `python look.py samples/x.py --views 40:18,215:22 --size 800x560` gives a good overview.
