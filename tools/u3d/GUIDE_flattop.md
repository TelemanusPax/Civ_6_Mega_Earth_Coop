# Carriers and submarines: kit/flattop.py, kit/submarine.py

First version, being extended. `from kit.flattop import *` for carriers, `from kit.submarine import *` for submarines (it brings everything of flattop along).
Read the samples next to this guide: `samples/cr_enterprise.py`, `cr_akagi.py`, `su_gato.py`, `su_peral.py`. Copy the nearest one and change it.

**Measures are METRES of the real ship:** x forward from its middle, +y to port, z up from the waterline. `Ship` brings everything to the game's size. Plans (`o`) are outlines seen from above, points (x, y).
Material names of the kit: `ship` (painted steel), `fit` (fittings), `dark`, `wire`, `gunsteel`, `propbronze`. `Ship(..., ship=..., fit=...)` repaints them for one ship.

## Ship
```python
s = Ship("Name", loa, "AircraftCarrier" | "Submarine", x0=0, sink=0, ship=seapaint(...), fit=coat(...))   # loa: length over all
s.add(part or [parts], "label", bone=None, pivot=None, soft=False)     # bone + pivot (metres): a moving part; soft=True for men and cloth
s.guns(kind, [(x, y, z, direction[, elevation])], el=12, tub=None, wall=1.1, live=False, **settings)   # 0 ahead, 90 port, -90 starboard. tub: radius of a round shield
s.park(kind, [(x, y, heading)], deck, fold=False, top=, under=, sign=INSIGNIA["japan"], code=, tips=, stripe=)   # aircraft or helicopters
return s.figure(view="35:18", count=True)
```
`GUNS`: bofors4 bofors2 bofors oerlikon oerlikon2 type96x2 type96x3 pompom8 pompom4 us5in38 us5in25 jp12cm2 jp127x2 de105x2 uk4in2 uk45in2 ak726 jp20cm gun15cm gun15cm2. Own guns: `mount(tubes, L, r, r1, h, foot, breech, shield, feed, ...)`, `turret(...)`, `casemate(...)`.

## Paint
- `seapaint(c, boot, below, wl=(-1, .6), camo=None, size=26, plates=(7, 2.1), rust, salt, dirt, fade, rough, dent, top=None, slots=(), girth=False, rivets=None, wet=.5, grain=1)`: ship's side. camo "#a,#b" or [(colour, [(x, z), ...])]; slots: rows of holes `(key, x0, x1, place, height, pitch, length)`, key "z" height, "d" metres below the casing deck; grain .2-.5 for small boats.
- `deckpaint(c, kind="wood"|"steel"|"tiles", plank=.3, along=False, strips=0, joints=0, stain, tyres, zone=(x aft, x fwd, half width), worn=None, gap=.07)` (gap .25 = open slats)
- `coat(c, rough, metal, dirt, shiny, edge, emit)` fittings, `marking(c, worn)` lines and signs, `mesh_net(c, cell, bar)` nets, `curtain(c, rib)` roller shutter, `GLASS`.

## Hull and deck of a carrier
- `h = Hull(lines, top, mid=(-15, 10), tweak=None)`; lines from the keel up: `(z, x stern, x bow, half breadth, bow fullness, stern fullness[, bow roundness, stern roundness, transom])`; top: deck edge height, number or (x, z) points. Methods: `part(mat, deck, rust=[(x, z, down, width)])`, `y(x, z)`, `on(x, z, side, out)`, `deck(x)`, `edge(x0, x1, step, dz, out, side)`, `scuttles(z, x0, x1, step, skip=)`, `strake(z, x0, x1, r)`, `marks(x)`, `sign(flat, x, z, side)`.
- `d = Deck(port, star=None, z=17, thick=.6, stern=(length, drop), bow=(length, drop), slope=[(x, dz)], ski=(x, angle))`; port, star: edge points (x, y). Methods: `part(mat, rim, under)`, `edge(side, x0, x1, step, out, dz)`, `body(outline, z0)` hangar walls up to the deck, `lay(flat)`, `line(a, b, w, dash, mat)`, `ring(x, y, r, w)`, `shape(outline, mat)`, `text(s, x, y, h, w, look="fwd"|"aft")`, `frame(x, y, l, w)`.
- `lift(d, x, y, l, w, down=0, cut=None)`, `arrestor(d, xs, half)`, `barrier(d, x, half, up)`, `girders(d, x0, x1, step, depth)`, `posts(foot, head, r)`, `catwalk(d.edge(...), w, drop, wall, high, knees, net=None)`, `bays((x, y) aft, (x, y) forward, z0, z1, "oshwpdl", side, roller=curtain())` o open, s shutter, h half open, w wall, p scuttles, d door, l louvres.
- `sponson(plan, z, wall, drop, y=side of the hull)`, `sidefunnel(x, y, z, l, w, reach, drop, side, up)`.

## Superstructure and fittings (both kinds of ship)
- plans: `plan(x0, x1, y0, y1=None, aft=radius, fwd=radius)`, `circle(x, y, r)`, `offset(o, d)`, `foil(x0, x1, w, nose, tail)` (submarine)
- `house(o, z0, z1, port=(height, distance), win=dict(z=, h=, w=, sel=lambda x, y, nx, ny: ...), doors=[(x, y)], wall=, over=, lean=, belt=)`, `balcony(o, z, wall, kind="wall"|"rail", brackets=inner plan)`, `prism(o, z0, z1)`, `tub(o, z0, z1)`, `block(a, b)`
- `funnel(x, y, l, w, z0, z1, rake, k, taper, cap, uptakes, pipes, rib, walkway)`, `tripod(x, y, z0, z1, spread, r, r2)`, `lattice(a, b, w0, w1, bays)`, `yard(x, y, z, w, gaffs, z1)`, `mantlets(line, z)`, `crest(r)`
- radars, all looking along +X from the origin: `dish(r)`, `mattress(w, h, cells, curve)`, `bar_radar(w, h)`, `director(mat, size, arms, ant)`, `searchlight(r)`
- `rail(points, h, step, wires)`, `ladder(a, b, w, side=, steps=)`, `raft(l, w)`, `bollard()`, `anchor(h)`, `chain(P)`, `windlass()`, `vent()`, `clutter(line, z, step, kinds="lvhbr")`, `boat(l, b, h, kind)`, `davit()`, `crane(l, el, post)`, `flag(design, l, h)`, `ribs(line, z0, z1, step)`, `tractor()`, `crew(spots)`, `sailor(jersey, trousers, pose, cap)`, `letters(text, h)`
- `screw(D, blades, pitch, width, skew, left=)`, `shaft(a, b, r, strut, foot)`, `rudder(chord, h, sweep, taper)`
- helpers: `stamp(part, places)`, `at(pos, direction)`, `pair(part)`, `mirror(part)`, `bars(A, B, r)`, `wire(P, r)`, `project(flat, onto, way)`, `union(flat)`
- `aircraft(kind, fold, top, under, sign, sign2, code, spin, tips, stripe, frame, detail)`: `PLANES`; `helicopter(kind, top, fold)`: `HELICOPTERS`

## Submarine hull and tower
- `h = Shell(rows, stem, stern, reach)`: stations stern to bow `(x, keel z, top z, half width, z of the widest place[, fullness below, above])`; `shape(kind, loa, beam, draft, free)` gives a typical one: "ship" "single" "spindle" "drop". `c = Casing(h, [(x, deck z, half width, foot z)], edge, camber)`. Both: `part(...)`, `deck(x)`, `y(x, z)`, `on(...)`, `sign(...)`.
- `tower([(z, plan), ...], floor=None, deck=, wells=[(plan, depth)], roof=)`, `shears(h, gap, plates, platform)`, `periscope(h, r, head)`, `snort()`, `radar("sj"|"sd"|"bar"|"drum"|"box")`, `whip(h)`, `loopant(r)`
- `hatch(r, h, open_)`, `cleat()`, `liftring()`, `buoy()`, `netcutter()`, `jumpwire(points)`, `saddle(rows)`, `hydroplane(span, chord, t)`, `guard(P)`, `shutter(l, h)`, `tubemouth(r, l, cap=)`

## Bones
| rig | bone | what belongs on it |
|---|---|---|
| AircraftCarrier | ship | everything that does not move (the default) |
| | antenna | the big radar or director, `pivot` on its axis; it turns full circles in idle and run |
| | gunsRow5..8_right | the island's light guns, `s.guns(..., live=True)` (four of them); they swing up in AttackAirRight |
| | other gunsRow* | taken in order by `s.guns` |
| Submarine | Submarine_Main | everything that does not move |
| | Submarine_Prop_01 / _02 | port / starboard screw, pivot in the hub |
| | Submarine_MainGun, _AntiAirGun | first and second gun given to `s.guns` |

Animations: carrier idle `AircraftCarrier_IdleA`, run `AircraftCarrier_RunA`, attack `AircraftCarrier_AttackAirRight` (aircraft), `AttackLeft/Right`, death `AircraftCarrier_DeathA`.
Submarine (the game shares the set of the nuclear boat): idle `Nuclear_Submarine_IdleSurfacedA`, run `Nuclear_Submarine_RunSurfaceA`, attack `Nuclear_Submarine_Attack_Torpedos`, death `Nuclear_Submarine_Death`.

## Tips
- Look at sides, not only at the hero view: `python look.py FILE.py --views=35:18,215:14 --size 800x500`, details with `--target x,y,z --zoom 4` (game units).
- Keep parts sunk 5-10 cm into their neighbour so nothing floats; two faces in the same plane flicker, leave 2-3 cm.
