# Clothes: how to dress a soldier

`kit/garment.py`, `kit/drapery.py`, `kit/drape.py`, `kit/skin.py` are finished tools (read-only for you). They cut a garment round a real body, let Blender's cloth simulation drape it, and give it the bone weights, so it moves with the game's animations.

```python
from kit.core import *
from kit.figure import Figure
from kit.skin import Body
from kit.garment import Outfit, Z

def build(what="redcoat"):
    f = Figure("Redcoat", "Musketman_ArmorA")
    o = Outfit(Body(dict(muscle=.6, fat=.2)))          # body build: see human.BUILD
    o.tight("stockings", "wool #e8e4da", t=(.5, 1.6))  # always from the inside to the outside
    o.legs("breeches", "broadcloth #d9cfb0", length=.56, ease={0: 2.5, .25: 2.5, .45: 2, .56: .8})
    c = o.top("coat", "broadcloth #9b2024", hem="thigh", flare=9, ease=dict(chest=1.5, waist=1.2, hip=2.5), straight=0,
              front=[("neck", .6), ("waist", .6), ("hip", 4), ("thigh", 9)], vents=[(180, "waist", 1)], full=(1.05, 1.1, 1.25), sleeve=.93, arm=(1.8, 2.2, 2.6))
    o.collar(c, 4.5, mat="broadcloth #d8c08a"); o.cuffs(c, 9, "broadcloth #d8c08a", buttons=3)
    for s in (1, -1):
        o.flat(c, s * 1.2, (s * 5.5, s * 9), 8.1, 10.6, "broadcloth #d8c08a")    # lapels
        o.row(c, (s * 7.6, s * 4.4), 10.45, 8.2, 8, "brass")                     # buttons
        o.pocket(c, s * 13, 6.9, 15, .1, 6)                                      # pocket flaps
    o.trim(c, "hem", "gold", 1.0); o.trim(c, "front", "gold", 1.0)
    o.sling(1, -85, 6.9, 6, "leather #e6dfd0"); o.belt("waist", 5, "leather #e6dfd0")
    o.dress(f)                                          # hands everything to the figure, hides covered faces
    return f
```

**Fit.** Sleeves, trouser legs and coat bodies follow the skin like tailored clothes: `ease` and `arm` up to about 3 cm count about half (2 cm gives a coat sleeve of about 42/38/34/28 cm round at upper arm, elbow, forearm, wrist), 5 cm is loose, 8 and more is a wide robe. Layers worn below are allowed for by themselves.
**Units.** Looseness, widths, lengths of trims: **cm**. Heights: names or units. `Z(name)`: neck 10.9, chest 9.5, rib 8.9, waist 8.05, navel 7.75, hip 7.0, seat 6.4, crotch 6.0, thigh 5.1, knee 3.85, calf 2.6, shin 1.9, ankle 1.05, foot .45, floor .12.
**Angles** round the body: 0 front, 90 left, 180 back, -90 right. **Sideways** (`y`): + = the man's left. The man stands with his arms held away from the body (rest pose); hands are at z 6.9.
**Shares** along a limb: 0 shoulder / hip, about .5 elbow / knee, 1 wrist / ankle.

## Garments with real folds (5-15 s each, afterwards kept in a cache, so changing colours, trims and gear is quick)
| | |
|---|---|
| `o.top(label, mat, ease={height: cm}, hem, flare, straight, sleeve, arm=(shoulder, elbow, cuff), neck=(radius, V depth), front=[(height, half gap)...], vents=[(angle, height, gap)], full=(trunk, sleeve, hem), slack=(trunk, sleeve), cinch=(heights,), pins, cuts, areas)` | shirts, coats, tunics, robes, waistcoats. `ease` = looseness; `straight` 0 follows the waist .. 1 hangs from chest and hips; `sleeve` share it reaches (1 wrist, .5 elbow, None = sleeveless); `front` = open front (gap .05 = closed but cut); `full` = more cloth than needed gives folds (tailored 1.02-1.06, shirts 1.12-1.2, robes 1.25); `cinch=("waist",)` is held by a belt |
| `o.legs(label, mat, waist, length, ease={share: cm}, crotch, full, slack, tuck, areas)` | breeches, trousers, shorts, wide shalwar; `crotch` cm it hangs lower; `tuck=.55` tight below the knee for boots, puttees, gaiters |
| `o.skirt(label, mat, waist, hem, ease, flare, full, vents, pleats=(number, depth, from, to))` | kilts, sarongs, coat skirts, hakama front, loincloths |
| `o.cape(label, mat, hem, side, front, ease, flare, full)` | cloak hanging behind the arms |
| `o.poncho(label, mat, hem, arm, corner, drop)` | poncho, ruana, blanket over both arms |
| `o.mantle(label, mat, shoulder, hem, flare, low, roll)` | cloth over one shoulder: kente, toga, wraps |

They return a `Cloth c`. Extra options for all: `fabric="wool"` (linen cotton wool broadcloth canvas silk velvet brocade felt quilt leather suede mail hide: weight and stiffness; default from the material), `thick` cm, `frames` 36, `cuts={"name": fn}` (cloth is removed where `fn(points) > 0`; the edge gets that name), `areas=[(fn, mat)]` (parts of the cloth where `fn(points) < 0` get another material, with a clean border: `o.stripe(width, "leg"|"arm", angle)`, `o.below("arm", .8)`, or your own function of points; `o.angle(P)`, `o.limb_place(P, "arm")` help).

## Close to the skin, no simulation (about 1 s)
`o.tight(label, mat, limb="leg"|"arm"|"trunk", t=(from, to), z=(low, high), thick, sag, areas)` stockings, leggings, gloves without fingers, vests seen under an open coat, bodysuits. `o.puttees(mat, t, turns, thick)`.

## Tailoring on a garment `c`
- `o.collar(c, height, fall, mat, lean, spread, point, open_)` standing collar, or turned down when `fall` > 0. `o.cuffs(c, height, mat, out, flare, slit, buttons, dip)`; `dip` = pointed.
- `o.trim(c, edge, mat, width, inset)` lace, piping, binding, fur edge along an edge: `neck hem cuff front armhole waist ends vent0 vent1 ...`.
- `o.flat(c, y0, y1, z0, z1, mat, back, swell)` a sewn-on panel seen from the front or back; `y0`, `y1` may be (bottom, top) pairs. `o.panel(c, B, mat)` the same for any grid of places `B` (rows, columns, 3) on the shell. `o.pocket(c, y, z, w, h, flap, back)`.
- `o.buttons(c, B, mat, r, kind="dome|flat|knot|toggle")`, `o.row(c, y, z0, z1, n)`, `o.lace(c, B, mat, width)` braid along places, `o.frogs(c, rows, z, width)` hussar braid.
- Places on the shell: `o.front(c, y, z, back=False)` (y in **units**, z in units), `o.on_arm(c, share, angle, side)`. `c.at(places, lift)` gives the point on the draped cloth and the normal; `c.edge(name)`.

## On top of everything
- `o.belt(z, width, mat, tilt)`, `o.sling(side, low angle, low height, width, mat)` cross-belt, `o.band("LArm", t, width, mat)`, `o.lay(points, width, mat, closed, taper)` any strap or ribbon. They return `(part, P, N)`; `o.string(part, P, N, n)` hangs n copies of a small part on a strap (cartridges, pouches, coins).
- `o.sash(z, height, mat, folds, depth, tilt)` cloth wound round the waist, `o.knot(angle, z, size, mat)`, `o.hang(angle, z, length, width, mat, folds, fringe)` hanging ends, flaps, loincloth fronts, tabards. `o.bundle(points, mat, r, closed)` a roll (blanket roll, thick scarf). `o.neckcloth(z, mat, folds)`.
- `o.cord(points, r, mat, twist)`, `o.beads(points, r, mat, mats=[...], closed)`, `o.fringe(points, length, mat)` (free part).
- `o.put(part, angle, z | at=point, turn, lift, upright, label, rigid=True)` hangs a rigid thing on the body. Model it with its **back on the plane x = 0, looking to +X, top +Z**, origin where it touches. `rigid=False` lets it bend with the cloth.
- `o.spot(angle, z)` gives points and normals on the outside.
- `o.layer(part, label, grow=False)` adds your own part (it needs weights: `o.weights(part, smooth=3)`).

## Advice
- Three or four simulated garments per man are enough. What is hidden need not exist: under a closed coat only the shirt collar shows (`o.neckcloth` or a small strip).
- Look from hero, front, left and back, then in motion: `--anim Musketman_Shoot --frames 0,30,60` and `--anim Conquistador_RunFwdA --frames 0,8,16` (figures on `Musketman_ArmorA`), `Redcoat_AttackA`, `Redcoat_RunFwdA`.
- Look closely at details: `--target 1,0,9.5 --zoom 2.5`.
- Tailoring makes it believable: collars, cuffs, seams, pockets, buttons and buttonholes, piping, linings, belts that press the cloth, wear and dirt (`wear= dirt=` in the material text).
- A garment that looks wrong usually has too much `ease` or `full`, or lies under something it should lie over.
