# Boats of Asia, Africa, the Americas and Oceania: `from kit.boats import *`

Everything is in **metres in ship space**: bow +X, left side (port) +Y, up +Z, water surface z = 0, x = 0 the middle of the ship. `Vessel` turns this into the game's size and pose, so patterns and wear keep their real scale.
Samples to copy from: `samples/ca_redjunk.py` (junk), `pr_baghlah.py` (dhow, guns, carving), `pr_wakataua.py` (dugout, paddles, openwork), `ca_tankwa.py` (reeds), `fr_atakebune.py` (oars, towers, roofs, dragon).

## The way of a unit file
1. `V = Vessel("Name", RIG, length, x=0, ground="sea")` - `length` over all in metres (with bowsprit), `x` = the metre mark that comes to the middle. Ground `river`, `sea`, `beach`.
2. `h = Hull(...)` the lines. 3. `V.add([parts], "label")` for all that is fast on the ship. 4. `V.sail`, `V.gun`, `V.row`, `V.flag` for all that moves. 5. `CREW = [(x, y, z of the feet, heading in degrees, "pose"), ...]`: people are added later. `return V`.

| rig | use for | sails: keys for V.sail | guns L / R | flag bones | oars: bone for V.row |
|---|---|---|---|---|---|
| `Caravel` | slot CA | `main` `front` `top` `rear` | 2 / 2, swivel guns that rise to fire: give the barrel only, pivot at the origin | FlagA-D | `SailMainDownLeft` |
| `Frigate` | slot FR | `sq1` ... `sq9` `jib` `rear` | 7 / 7, whole gun recoils | none: V.flag makes a fast flag | `Sail1A` |
| `PrivateerA` | slot PR | `low` `mid` `top` `stay` `rear` `jib` | 6 / 6, whole gun recoils | FlagBase, FlagA, FlagB | `SailMainLowC` |

Animations: `RIGS[rig]` has `idle`, `run`, `attack` (left, right) and `death`: Caravel_IdleA, Caravel_RunA, Caravel_Attack_Cannons_L/_R, Caravel_Death; Frigate_IdleA, Frigate_RunA, Frigate_AttackL/R, Frigate_DeathA; Privateer_IdleA, Privateer_RunA, Privateer_Attack_L/_R, Privateer_Death. Everything without a bone goes on `Body` (Base on PrivateerA). Unused bones may stay empty.

## Vessel
- `V.add(part or [parts], "label", bone=None)`; `V.sail([cloth, battens, sheets], "main", gain=.6, label="sail main")` spreads the weights over the sail's bones; parts need `at["sail"]`, which cloth(), battens(), sheet() have (`sail.tag(part)` gives it to others). Yards, ties, halyards: `V.add`.
- `V.gun(gun(...), "L", i, (x, y, z deck))`, i counts from the bow. `V.row(bank(...) or paddles(...), bone, gain)`. `V.flag(flag(...))` one long flag, to=(1, y, 0): ships run before the wind. More flags: V.add(flag(...)). `V.man(part, (x, y, z), turn)`.

## Hull(stern, stem, sheer, keel, beam, full, floor, rise, tumble, thick)
stern, stem: side view of the ends from keel to top edge `[(x, z), ...]`; sheer, keel: top edge and bottom `[(x, z)]` (same end points); beam: half breadth `[(x, y)]`, > 0 at an end = flat end; full: 1 = V, 2 = round, 4 = box, number or `[(x, p)]`; floor: flat part of the bottom 0-1; rise: its slope; tumble > 0 leans in, < 0 flares; thick.
- Skins: `h.shell(n planks, mt, inner, nt, ports=[(x, z, w, h)], lap=0, zones=())`, `h.end("stern"|"stem", n, mt, inner)` flat ends, `h.wings("stem", long, rise)` ears of a junk, `h.log(mt, g0, g1, out=0)` dugout or hide (g = part of the girth; second call with out > 0 = washstrake), `h.stalks(n, h, colors=[...], bind=.4, inside=False)` reeds, `h.port(i, lid=mt)` frame of hole i.
- Timbers: `h.rail(w, h, mt)`, `h.strip(x0, x1, z, w, h, mt)` wale (z number, function or text `"-.5"` = below the top edge), `h.post("stem", w, d, mt, more=[(x, z)...])` tall prows, `h.keel()`, `h.rib(x)`, `h.stanchions(xs, z)`, `h.studs(xs, z0, z1)`, `h.thwart(x, drop=.2)`.
- Inside: `h.deck(z or [(x, z)], x0, x1, mt=planks(...))` (keep it above z = 0.05 or the water shows), `bulkhead(h, x, z0, z1, doors=[(y, w, planks)])`, `h.litter(z, x0, x1)`.
- On the hull: `h.on(part, x, z)` rigid; `h.lay(part, x, z)` bent round the side; `h.on_end`, `h.lay_end(part, "stern", z)`; `decal(h, x0, x1, z0, z1, "file.png")`, `h.end_picture("stern", "file.png", z0, z1)`. Flat parts have x to the bow, y up, z outwards. Measures: `h.y(x, z)`, `h.zs(x)`, `h.zk(x)`, `h.side(x, z)` -> points, normals.

## Masts and sails
`Mast((x, y, z), height, r=(foot, middle, top), rake=0, bands=0, band="iron"|"rope", truck=True|"dhow", top_mt=, top_from=)`: `.part .at(h) .stays(h, [feet], r, eye=True|"tackle"|False)`; `tabernacle(mast)`.
`Sail(tack, clew, peak, throat, belly=.1, wind=(.4,-1,0), hold=("head",), luff, leech, head, foot, battens=0, mast=mast, swing=deg, twist=deg, flutes=n, off=)`: corners fore-low, aft-low, aft-top, fore-top.
| rig | corners and options |
|---|---|
| junk | hold=("head","foot"), battens=7, fan=[...], leech=.1, mast=, swing=20 |
| lateen | throat = tack almost, head = long yard; settee: throat 2-3 m above the tack; flutes=14, foot=-.05 |
| tanja | tilted rectangle, hold=("head","foot"), spars on both |
| crab claw | peak = throat far aft and up, hold=("luff","foot"), spars on luff and foot |
| square | corners across the ship (y), wind=(1,0,0), hold=("head",) |
| jib, staysail | throat = peak, hold=("luff",) |
Parts: `s.cloth(sailcloth(...))`, `s.spar("head", r, over, mt, kind="spar"|"bamboo", fish=.5)`, `s.ties("head")`, `s.battens()`, `s.parrels(mast)`, `s.lifts(mast)`, `s.sheet([(u, v)...], to)`, `halyard(mast, s, u)`, `s.at(u, v, out)`.
`flag((x, y, z), w, h, to, mt, wave, taper, cut, teeth, pole)`, `banner(w, h, pole, mt)`, `standard(kind)`: bell gourd cross disc trident parasol tug lantern.

## Oars and guns
`bank(h, xs, L, z, dip, sweep, inboard, thole, rng, **oar)`, `paddles(h, xs, L, dip, lean, rake, **oar)`, `oar(L, blade=(l, w), r, style, knob, paint, fine)`; styles leaf spade square maori diamond round long beaver.
`gun(L, bore, style, mount)`: styles iron bronze chinese lantaka; mounts truck bed slide fork None. `swivel(L, bore, style, post)` -> (barrel, mount). `muzzle(L, bore)` for closed ports.

## Houses, roofs, deck gear
`cabin(x0, x1, y0, y1, z0, z1, n, mt, holes=dict(F=[(from, to, plank, plank)]))`, `hoop_roof(x0, x1, half, z, rise, mats, hoops)`, `gable_roof(x0, x1, y0, y1, z, rise, mt="planks"|"thatch")`, `tile_roof(...)`, `gallery(h, x0, x1, z0, z1)`, `window`, `lattice`, `fence(P, h, step, style)`, `ladder(a, b)`, `hatch(x0, x1, w, z, tarp=)`, `windlass`, `rudder([(foot), (head), outline...], holes=n, tiller=)`.
`jar basket(fill=) barrel_cask crate sack faggot fish coil anchor_wood anchor_iron(flukes=) lantern drum gong shield(style) spear spear_rack bundle` stand on z = 0 round the origin.

## Ornament
Curves for `relief(curves, h, mt, cross)`: `spiral vine rosette crest(kind) clouds takarangi arch`; `openwork(panel(A, B))` pierced boards; `mask("maori"|"beast"|"bird", size)`, `dragon(P, r)`, `dragon_head(size)`, `oculus(r, "qing"|"viet")`, `tuft`, `feathers(P)`, `strands`, `lock`. Pictures are drawn by `art/boats_art.py`.

## Materials (metres)
`planks(c, painted, zones, wide)`, `adzed(c)`, `carved(c, deep, lines)`, `reed(c)`, `sailcloth(c, "canvas"|"mat")`, `rope_mat(c)`; `zones=((colour, painted), ...)` go with `zones=(fn(P) > 0, ...)` of the skin. All kinds of mat.py work too. Inside and deck: `wet=0`.
Timbers and ropes: `timber(P, w, h)`, `spar(P, r)`, `bamboo(P, r)`, `line(P, r, sag)`, `lash(at, axis, r)`, `band`, `block`, `tackle(a, b)`, `stick`, `plate`, `boards(outline)`.

## Tips
- Look: `python look.py samples/x.py --views=-35:12,-90:6 --size 800x640`, close-up `--target x,y,z --zoom 4` (game units). `BOATS_COUNT=1` prints the triangles of each label.
- Keep under 120 000 triangles: `fine=False` for oars, `muzzle` for guns behind ports, `cross="ridge"` for relief, `band` in place of `lash` in long rows.
- Dark, greyish colours look real; the light is strong. Bright paint only on small areas.
(First version; the example and more functions follow.)
