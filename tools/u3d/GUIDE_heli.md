# Helicopters 1945-1975 (`kit/heli.py`, `samples/he_*.py`)

**All sizes are real METRES**: +X forward, +Y left, +Z up, wheels or skids stand on z = 0, x = 0 is the rotor mast. `Heli(...).figure()` scales to the game's size and places the bones.
Each type is one function in a sample file; a unit of that type is a short file that calls it with its own paint, doors, crew and arms:

| type | call | roster |
|---|---|---|
| Bell UH-1D/H | `he_huey.huey(name, paint, doors="open\|closed\|off", gunners=True, ...)` | USA, Comanche, Spain, Ottomans, Maori, Brazil |
| Alouette III | `he_alouette.alouette(...)` (in work) | France, Zulu, Mughal, Bengal |
| Mi-4 / Z-5 | `he_mi4.mi4(...)` (in work) | Russia, Durrani, Marathas, Qing, Vietnam, Java |
| H-21 | `he_h21.h21(...)` (in work) | Lunda, Tlingit |

```python
"""UH-1H of the Spanish army (FAMET)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "samples"))
from he_huey import *

def paint(f, pylon, cowl, shaft, tail, wing):          # the skins whose canvases you paint
    for s in (f, pylon, cowl, shaft, tail, wing):
        s.canvas.base("#4b4d33", .55, fade=.35, dirt=.35, streak=.3, chips=.3)
    lines_of(f, pylon, cowl, shaft, tail, wing)        # panel lines and rivets of the type
    f.canvas.mark("spain", -3.2, 1.35, .42).text("ET-261", -4.6, 1.43, .20, "#d4d1c4").text("EJERCITO DE TIERRA", 1.2, .72, .09)

def build(**a):
    return huey("FAMET Huey", paint, doors="closed", gunners=False).figure()
```

## A new type
```python
h = Heli("Name", x=(nose, tail end), mast=(0, 3.5), tilt=2, turns="left|right", tail=(x, y, z), second=(x, height), tilt2=0, body=(x, z))
f = hull(TOP, BOTTOM, WIDTH, widest=..., kt=.., kb=.., lean=.., bow=.., name="unique", inner="quilt #5c604c", step=.12)   # lines traced from a three-view, nose to tail
f.window(poly([...], "both"))  f.door(rect(...), windows=..., move=slide(-1.2, .06))  f.hole(...)
f.canvas.base("#46462e").line(...).rivets(...).mark("us", x, z, size).text("ARMY", x, z, size)
h.add(f); h.main(*head_hinged(3, 3.5, 2.6)); h.tail(tail_rotor(3, .95)); h.add(part, "label"); return h.figure()
```
Take the outline from a three-view drawing in metres; 12-20 points per line are enough. Different skins need different `name`s.

### Skins
- `hull(top, bottom, width, widest, kt, kb, lean, bow, res, caps, ...)`: `top`, `bottom` = [(x, z)], `width` = [(x, half width)] nose to tail; same first point in both and width 0 = round nose; `(x, v, 0)` = sharp corner. `kt`, `kb`: boxiness above / below the widest place (2 round, 4 rounded box, 7 box), `lean`: sides leaning in, `bow`: sides lag behind the middle (curved windscreen); each a number or [(x, value)].
- `fin([(leading edge, trailing edge, thickness), ...], camber, tip, blunt)` fins, stabilisers, stub wings. `turned([(distance, radius), ...], a, b)` tanks, spinners, gearboxes, intakes.
- Options of all skins: `name, step` (facet size), `inner` (material inside; None = closed body), `thick, ppm` (pixels per metre), `paint` (a material text instead of a canvas).
- `f.window(region, frame, high, deep, glass="pane|pane_green|pane_dark", rim)`, `f.hole(region, frame, rim, deep)`,
  `f.door(region, windows=region, move=matrix, off=False, proud, inner, extra=[parts], seal, opening=region)`; `move=slide(dx, out, yaw)` or `swing(a, b, degrees)`.
- `f.strip(region | f.trace([(x, z), ...]), w, h, mat)` raised bands, rails; `f.ribs([x, ...], w, h, mat)` frames inside; `f.floor(z, (x0, x1))`, `f.wall(x, (z0, z1), holes=[...])` fit into the hull.
- `f.on(part, u, v, view, turn, lift=)` puts a part modelled on the xy plane (z outwards) on the skin; `f.at(u, v, view)` -> point, normal.
- Bubble cabins: a `hull` or `turned` skin whose windows cover nearly everything; the bars are left between the regions: `f.window(all - seg([(x, z), ...], .05))`.

### Regions (places on a skin, metres)
`poly(points, view, r)  rect(u0, v0, u1, v1, view, r, slant)  disc(u, v, r, view)  seg(points, w, view)  block(x=(a, b), y=, z=, ay=)  plane(p, n)  pipe(a, b, r)  outside(other skin)`
Views: `left right both front back top bottom`; side views use (x, z), front (y, z), top (x, y). Combine: `a | b`, `a & b`, `a - b`, `a + .01` (grown), `abs(a)` (outline).

### Canvas `f.canvas` (paint, 240 pixels per metre)
`base(colour, rough, fade, dirt, streak, chips, wobble, coat, soil)  area(region, colour, soft, rough, worn)  camo([(colour, pattern), ...], soft)` (patterns: regions or `lv.bands, lv.blotches, lv.mottle, lv.areas, lv.splinter`)
`line(region | trace, w, depth)  rivets(region | trace, pitch, side, rows)  panel(region, fasteners=12)  grille(region, step, along)  bare(region, amount, primer)  soot([(x, y, z), ...], w0, w1, strength)`
`mark(insignia | lv.Art, u, v, size, view, turn, worn)  text("ARMY", u, v, size, colour, view, stencil=.1)`. Insignia names: `lv.INSIGNIA` in kit/livery.py.

### Rotors
- `blade(r0, r1, chord, thick, twist, pitch, cone, bend, mat, bands=[(r0, r1, mat)], doubler, cut, tab)`; droop of a standing rotor: `cone=0, bend=-.3`; flying: `cone=2..4`.
- `head_bell(z, base, bolt_r, bar=2.75, k)` two blades, see-saw, with or without stabiliser bar. `head_hinged(n, z, base, e1, e2, root, k, damper="cylinder|drum|cables|none", cap="dome|ring|plate", sleeve)` 3-5 blades. Both return (turning, fixed): `h.main(turning + blades, fixed)`. `swash(...)` alone too.
- `tail_rotor(n, r, chord, root, hub="yoke|star", mat, bands, shaft, side=1 left | -1 right)`: `h.tail(...)`.
- Tandem: `Heli(..., second=(x, height))` and `h.rear(turning, fixed)` modelled like the first one; it turns the other way by itself.

### Gear, cabin, crew
- `skids(x0, x1, y, tubes=((x, belly height), ...), r, rise, nose, belly)`, `wheel(r, w, rim, kind, tread)` round the y axis, `oleo(top, foot, r, split, link)`, `strut(a, b, r, flat)`, `torque_link`, `strut_cyl`.
- `seat(kind="pilot|armour|bucket|sling", w, mat, frame, h)` and `crew(...)` share the hip point as origin; `bench(w)`, `dash(w, h, cols, rows, hood)`, `console`, `cyclic`, `collective`, `pedals`, `gauge`, `cushion`, `belt`.
- `crew(pose="pilot|sit|gun|stand", suit, helmet="sph4|aph5|leather|headset|bare", helmet_mat, visor="down|up|dark", vest="plate|survival|life"|None, gloves, boots, skin, turn, nod, seed, detail=.7)`; own poses: `knees, feet, hands, bars, backs, lean`.

### Arms and fittings
- `gun(kind="m60|mag|aa52|m2|m1919|a127|sg43|mg151", can, belted, collector)`, `h.minigun("L", p)`, `pod(n=7|16|18|19|36, l, d, tube_d, nose="flat|cone")`, `missile(l, d, span, fins, nose)`, `cartridges(points)`.
- On the xy plane, use `f.on`: `whip, blade_antenna, nav_light, beacon, pitot, handle, latch, step_plate, wiper, louvres, mesh_screen`. Looking to +x: `lamp, exhaust(points, r), engine(l, r, kind="turbine|flat")`. `winch, mirror, lattice(boom, stations), guard, hose, rod, bolt, bolts, tin` (bevelled box), `plate`.

## Rig: game model `HelicopterA`
| bone | what belongs there |
|---|---|
| Body | everything that does not turn: hull, inside, crew, guns, gear |
| MainRotor | hub, blades, turning part of the swash plate (`h.main`) |
| TailRotor | tail rotor (`h.tail`), or the second main rotor of tandem types (`h.rear`) |
| MinigunL, MinigunR | barrels of rotary guns (`h.minigun`); they turn round their own axis in the attack |
| FX_* | effects only, no parts: `h.point(exhaust=, rockets=, guns=, FX_Hitloc_01=...)` |

Rotors with `turns="right"` (France, Soviet Union) are mirrored for you and their bone is turned over, so the game turns them the right way.
Animations: idle `Helicopter_IdleB`, run `Helicopter_Run` (`RunStart`, `RunStopA`), attack `Helicopter_AttackA`, death `Helicopter_DeathA`, also `TurnLeft`, `TurnRight`, `Dodge`, `HeroA`.

## Tips
- Look: `python look.py FILE.py --views hero,left,70:10,back --size 800x560`; close-ups need game units: nose is x = 22, tail end x = -20.8, the flying body sits about 15-18 units above the ground (`h.to(p)` gives the rest position).
- 15 000 - 125 000 triangles: `crew(detail=.5-.7)`; `step=.12-.16` for hulls.
