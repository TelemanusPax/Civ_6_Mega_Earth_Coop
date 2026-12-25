# Tanks and armoured cars: `from kit.tank import *` (it also gives everything of kit.core)

Measures are **real centimetres**: x forward, y left, z up, ground at z = 0, middle of the hull near x = 0. `Tank.done()` scales the model to the game's tank and hangs the parts on its bones.
Look up the real length, width, height, wheel sizes, track width and pitch of the type first; with true numbers the silhouette is right at once. Samples: `samples/tk_t34.py` (cast turret, drums, big wheels), `tk_sherman.py` (cast turret, bogies, stowage), `tk_a7v.py` (riveted box), `tk_ft17.py` (1917 light tank), `tk_greyhound.py` (armoured car).

## Vehicle
- `T = Tank(name, length, mid=0, size=36.9, seed=0)`: length = hull in cm (without gun), size = game units it becomes.
- `T.paint(color, camo=[(colour, amount)], style="blotch|band|patch", size=90, soft=1.5, line=(colour, width), angle, dust, mud, mudline, wear, rust, fade, rough, gloss, dust_color, mud_color, seed)`; size, soft, mudline in cm. `T.coat(name, color=...)` another paint for single parts (`mat=name`).
- `T.add(part or Plates or list, group)`; groups = bones, see the table. `T.side(part, w)` left running gear copied to the right, w = "body", "road" (moves with the ground), "front", "back".
- `T.tracks(y, link, rear, front, road, rollers=(), links=None, sag=3)`: y = middle of the left track; rear / front = (x, z, radius, part); road = [(x, radius, part[, z]), ...]; rollers = [(x, z, radius, part), ...]. The real links are laid round all wheels and sag between the rollers.
- `T.axles([(x, radius, car_wheel(...)[, steering angle[, y]]), ...], y)` wheels of an armoured car, pressed flat below.
- `T.mark(art, group, p, d, w= or h=, both=False, on=part, turn=0)` paints a mark on what is seen from p along d. `T.count()` prints triangles.
- `T.done(turret, pivot, gun, ring, hatchL, hatchR, arm, mg, muzzle=x, ground=, anim=)`: places of the bones in cm -> Figure.

## Placing
- `seat(p, normal, up, turn, lift)` 4x4 place: z of the part = normal, x = up the surface (forward on level ones). `part.xf(M)` puts it there. `on(part, p, d)` = place where a ray from p along d meets a part. `stamp(part, places)` many copies. `around(r, n, z)` places on a circle, `facing(...)` turns them round the y axis (wheels). `spaced(points, gap)`.
- Fittings are modelled standing on z = 0, x up the plate, so `H.put("glacis", part, y=.., z=..)` sets them on a slope.

## Armour
- `Plates(points, faces, t=4, b=.6, weld=.9, cut={face: [(dict(y=, z=), outline)]}, thick={face: t}, noweld=("a b",), only=())` flat plates with thickness, mitres and weld beads. points: name -> (x, y, z) of the left side; faces: name -> "a b c d"; "-a" = that point on the right. A face without "-" is built on both sides (the right one is "-name"). weld=0 for riveted ones.
  `H.put(face, part, both=False, x= y= z= (two of them), turn, lift, up)`, `H.rivets("front side", gap, inset_, r, kind, edges=["a b"])`, `H.at(...)`, `H.line(...)`, `H.extra.append(part)`, `H.shell` (only the plates, for marks).
- `stack([(z, [(x, y), ... left half from front to rear]), ...], names=None, roof=True, **as Plates)` turrets and boxes from outlines over each other: faces front, side1, side2 ..., rear, roof, next storey front2 ...
- `cast([(z, outline, radius), ...], n=4, rows=12, top=7, bottom=4, crown=2, floor=True, bend=fn)` cast turrets; `half([(x, y), ...])` = full outline from its left half; every level needs the same number of corners. `snout([(x, half width, z0, z1, boxiness), ...])` mantlets, collars. `bulge(side outline, width, r)` casting across the hull (Sherman nose, shield). `turned([(r, z), ...], seg, mat, axis)` and `yturn` (round y).
- `slab(outline, t, b, holes)` plate on z = 0; `block(l, w, h, b, taper)`; `prism(side outline, y0, y1)`; `sheet(line (x, z), y0, y1, t)` mudguards; `pipe(points, r, bend)`; `rect circle rounded inset dogbone split` outlines.
- `weld(points)`, `seam(part, points, d)` bead on a cast surface, `bolt(r, kind)`, `bolts(places, r, kind, n=normal)`: rivet flat hex nut cone flush.
- `pit(part, outline, M)` cuts a hatch opening into a closed cast body (needs floor=True), with the dark inside. `turret_ring(r, z)`.

## Running gear (axle along y, outer face +y)
- `wheel(r, w, style, tyre, hub, hub_out, n, hole, rib, bolts_, seg)`: disc dished holes spider star spoke wire ribbed steel; `twin(r, w, gap, **wheel)` double wheel for guide teeth; `sprocket(r, teeth, w, tooth, holes, hub)`; `roller_drive` (T-34).
- `link(kind, width, pitch, **options)`: cast waffle(T-34) soviet(T-54, PT-76, KV) light(Vickers, LT-38, Chi-Ha, AMX) churchill plate(1916-18, tractors) block chevron bar(American) pad(modern). `spare_links(link, n)`.
- `lever((x, z), (x, z), ra, rb, y, t)` arms; `vvss()` American bogie and `leaf_bogie()` -> (fixed part for "body", moving part for "road"); `spring(r, h)`, `leaf_spring(l, w, leaves)`.
- `car_wheel(r, w, rim, tread="ndt|lug|zigzag|rib|plain|solid", disc_="dish|combat|cone|wood|wire", nuts, holes, double=0)`, `tyre(...)`.

## Guns and fittings (barrel along +x)
- `barrel(length, calibre, [(x, radius), ...], muzzle="|swell|ring|single|double|pepper|cone", evac=(x, length, radius))`; `mg(kind, box=True, out=None)`: m2 m1919 dt dshk mg08 vickers hotchkiss besa type97 bren; `ball_mount(r, kind, out)`; `port(r)`.
- `cupola(r, h, slits, kind="drum|blocks|scopes|dome|plain", hole)`, `lid(outline, t, "flat|dome|ribbed")`, `split(outline)` two lids, `periscope("mk4|m6|block")`, `visor(w, h)`, `slit(w)`, `mushroom(r, h)` ventilator, `aerial(h)`, `eye(r)`, `handle(w, h)`, `hinge(w)`, `tow_hook`, `ushackle`, `headlight(r, guard, stalk)`, `taillight`.
- `grille(l, w, "louvre|bars|mesh|holes")`, `net`, `exhaust(points, r)`, `muffler(l, r)`; load: `shovel axe pick crowbar sledge saw wrench jack extinguisher box_ jerrycan fuel_drum roll pack strap cable tow_cable branch`.

## Marks
`sign((shape, "#colour"), ...)` lowest first; shapes `disc star(r, n, inner) crescent bar cross(kind) poly stroke text("213", weight, squeeze, stencil, hand)`, joined with `|`, cut with `-`, `.move .scale .turn .grow`. `text(s, font=True)` for Arabic, Hindi, Chinese, Amharic, small letters. `wrap(part, art, centre, z, h, a0, a1)` a band round a turret.

## Materials the parts use
armour, cast (rough), weld, link, spare, rubber, steelworn: made from `T.paint`. Fixed: gunmetal tool ash tarp strap hide pad optic lens exhaust dark inside copper shell cablesteel leaf. Any text of mat.py works too.

## Rig "TANKA"
| group | bone | what belongs on it, place |
|---|---|---|
| body | tankBody | hull and all that stands on it (rocks when driving and firing) |
| turret | tankTurret | turret; place = middle of the ring |
| pivot | tankMainGunPivot | mantlet, coaxial gun; place = trunnion |
| gun | tankMainGun | barrel; recoils along x |
| ring | hatchPivot | parent of both lids and the roof gun |
| hatchL, hatchR | turretHatchL / R | lids, **modelled shut**; the game opens them round x (hinge on their outer side); place = hinge |
| arm, mg | mgPivot, mg | roof gun: post, gun |
| (tracks, axles, side) | treadsL/R, treadsFront, treadsBack | done by `T.tracks` / `T.axles` / `T.side` |
Animations: idle `Tank_IdleA` (still, lids open), run `Tank_Run`, attack `Tank_AttackA` (recoil), death `Tank_TankDeathA` or `Tank_TankDeathC` (turret and lids fly off).

## A full unit file
```python
"""QING_TK: Vickers 6-ton Mark E Type B, Shanghai 1937 (all measures in cm)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kit.tank import *
def build():
    T = Tank("Vickers of Shanghai", 456)
    T.paint(color="#4c5638", camo=[("#7d6a45", .42)], size=80, soft=6, dust=.4, mud=.5, mudline=55, wear=.45, seed=4)
    # ---- running gear (left side, copied to the right): 8 small double wheels on two bogies, 4 return rollers
    y, tr = 105, link("light", 24, 10.2)
    w = twin(13, 6, 5, tyre=3, hub=4, hub_out=2, bolts_=None, seg=20)
    X = [b + d for b in (72, -76) for d in (-52, -18, 18, 52)]
    T.tracks(y, tr, (-196, 58, 24, wheel(24, 14, "spoke", n=8, tyre=0, hub=6)), (196, 64, 25, sprocket(26, 16, 15, 3, 1.6, holes=8, hub=7, hub_out=4)), [(x, 13, w) for x in X],
             rollers=[(x, 84, 7, wheel(7, 14, tyre=2, hub=3, hub_out=2, bolts_=None, seg=14)) for x in (128, 48, -36, -120)], sag=3)
    for b in (72, -76):
        T.side(yturn([(9, -20), (9, 9), (7, 12), (0, 12)], 20).move(b, y, 48), "body")
        T.side(leaf_spring(96, 7, 7, 1.0, -7).move(b, y + 4, 52), "road", b)
        for s in (-1, 1):
            T.side(lever((b, 48), (b + s * 35, 30), 8, 6, y + 10, 4), "road", b) and T.side(lever((b + s * 18, 18), (b + s * 52, 18), 5, 5, y + 12, 3, False), "road", b)
    # ---- hull of riveted plates: lower box, fighting compartment, engine cover
    H = Plates(dict(a=(150, 84, 32), b=(216, 84, 58), c=(208, 84, 84), d=(90, 84, 104), e=(-214, 84, 104), f=(-222, 84, 60), g=(-190, 84, 32)),
               dict(nose="a b -b -a", front="b c -c -b", glacis="c d -d -c", deck="d e -e -d", rear="e f -f -e", tail="f g -g -f", side="a b c d e f g", belly="g a -a -g"), t=1.8, weld=0)
    H.rivets("nose front glacis rear tail", 9, 3).rivets("side", 11, 3, edges=["b c", "c d", "e f"])
    H.put("glacis", slab(rounded(rect(44, 60), 4), 2, .5) + hinge(14, 1.5).move(22, -16, 1) + hinge(14, 1.5).move(22, 16, 1) + handle(14).move(-14, 0, 2), y=-30, x=128)
    for s in (62, -62):
        H.put("front", tow_hook(13, 11, 4), y=s, turn=180)
        H.put("glacis", headlight(8, True, 8), y=s * 1.1, x=112)
    S = stack([(104, [(92, 110), (-58, 110)]), (150, [(80, 104), (-54, 104)])], t=1.8, weld=0).rivets("front side1 rear roof", 9, 3)
    S.put("front", visor(34, 17), y=-34, z=132).copy(); S.put("front", port(3), y=46, z=130)
    S.put("side1", slit(14), x=40, z=134); S.put("-side1", slit(14), x=40, z=134)
    E = stack([(104, [(-58, 82), (-212, 82)]), (130, [(-54, 74), (-200, 68)])], t=1.6, weld=0).rivets("side1 rear roof", 10, 3)
    for s in (34, -34):
        E.put("roof", grille(104, 52, "louvre", 12, 3), x=-128, y=s)
    T.add([H, S, E])
    T.add(muffler(86, 9).rot("z", 90).move(-222, 0, 108) + exhaust([(-222, -44, 117), (-222, -62, 117), (-222, -66, 104)], 3.4))
    for s in (1, -1):                                           # mudguards with their brackets, tools
        m = sheet(fillet([(232, 74), (208, 100), (150, 104), (-190, 104), (-226, 88)], 16)[::-1], 92, 121, .8)
        m = m + bolts([(x, 117, 104.8) for x in range(-180, 150, 22)], .8)
        T.add(m if s > 0 else m.mirror("y"))
    T.add(shovel(90).move(-120, 113, 105.4) + box_(50, 18, 16).move(-10, -116, 105) + jack(40).rot("y", 90).move(-90, -112, 109) )
    # ---- turret: riveted drum, short 47 mm gun, coaxial machine gun
    R, g, c = 150, 176, (14, 8)
    tu = turned([(63, 0), (62, 40), (60, 43), (0, 45)], 56).move(*c, R + 1)
    T.add(tu + turned([(66, -1), (66, 2), (62, 2)], 56).move(*c, R) + bolts([M for z in (4, 37) for M in (seat((c[0] + 62.6 * math.cos(a), c[1] + 62.6 * math.sin(a), R + z), (math.cos(a), math.sin(a), 0)) for a in np.radians(np.arange(0, 360, 9)))], 1.0), "turret")
    top = lambda x, y_: on(tu, (x, y_, 300), up=(1, 0, 0))
    M = top(-8, 26)
    T.add(slab(circle(24, 32), 2.4, .6, [circle(20, 28)], keep=0).xf(M) + mushroom(9, 6).xf(top(34, -24)) + periscope().xf(top(40, 22)) + port(3).xf(on(tu, (0, 300, 176), (0, -1, 0))), "turret")
    T.add(lid(circle(21.5, 32), 2, "dome").move(-8, 26, M[2, 3] + 2.4), "hatchL")
    T.add(snout([(66, 30, g - 17, g + 17, 6), (80, 30, g - 17, g + 17, 6), (83, 28, g - 15, g + 15, 5)]) + snout([(80, 10, g - 10, g + 10, 3), (92, 8, g - 8, g + 8, 2.4)]) + bolts([seat((83, a, g + b), (1, 0, 0)) for a in (-25, 0, 25) for b in (-13, 13)], 1.2), "pivot")
    T.add(mg("vickers", False, out=46).move(80, -20, g - 4), "pivot")
    T.add(barrel(98, 4.7, [(0, 6.4), (30, 6.2), (30, 5.2), (98, 4.2)], "swell").move(84, 6, g), "gun")
    # ---- marks: white sun on blue
    sun = sign((disc(1), "#1d3c78"), (star(.86, 12, .56), "#e4e1d6"), (disc(.50), "#1d3c78"), (disc(.42), "#e4e1d6"))
    T.mark(sun, "turret", (c[0] - 6, 300, R + 22), (0, -1, 0), h=30, both=True, on=tu)
    T.mark(sign((text("567", 1.6), "#e4e1d6")), "body", (400, 30, 72), (-1, 0, 0), h=9, on=H.shell)
    return T.done(turret=(*c, R), pivot=(66, 0, g), gun=(84, 6, g), hatchL=(-8, 48, M[2, 3] + 3), muzzle=182, ground="mud")
```
