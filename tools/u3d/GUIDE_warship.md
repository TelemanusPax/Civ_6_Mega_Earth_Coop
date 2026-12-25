# Warships: ironclads (IR), battleships (BB), destroyers (DD)

`from kit.warship import *` (kit/warship.py). **Everything in REAL METRES**: x forward from amidships, y to port, z up from the waterline. `Ship.finish()` scales to the length of the game's model, places the bones and paints.
Look at `samples/bb_dreadnought.py` (battleship), `dd_fletcher.py` (destroyer), `ir_warrior.py` (broadside ironclad with rigging), `ir_monitor.py` (turret raft). Start your ship from the nearest sample. Every function has a docstring with all options.

## Working order
1. Find length, beam, draught, heights of the decks, positions of turrets, funnels, masts (drawings in your memory, the picture). `fr(share)` positions from the bow: `x = L * (.5 - share)`. Heights: man 1.75 m, deck 2.3-2.6 m, door 1.7 m, rail 1.05 m.
2. `Hull` + `skin()` + `deck()`, look from the side next to the picture. 3. Guns on `s.mount`. 4. `house` blocks, bridge, funnels, masts. 5. Boats, ventilators, deck gear, rails, crew, flags, numbers. 6. Close-ups; attack animation.

```python
from kit.warship import *

def build():
    h = Hull(114.8, 12.0, 4.2, [(-57.4, 3.0), (10, 3.6), (57.4, 6.7)], bow="raked", rake=3.6, stern="round")   # sheer: height of the side from stern to bow
    s = Ship("My Destroyer", 114.8, "DestroyerA", "usn_haze", hull=h, boot=(-.4, .4), rust=.3)                  # name, length, game rig, paint scheme
    s.add([h.skin(), h.deck()])                                       # Parts or lists of Parts, default bone = the hull
    s.mount(turret("usn5", 2.7, 1, 1, .127, 3.4, "slim"), 38, z=5.1)  # x, height of the deck; the ship finds the firing bone
    s.mount(turret("usn5", 2.7, 1, 1, .127, 3.4, "slim"), -44, z=3.1, yaw=180)
    s.add(house(rrect(12, 6, (2.5, .3), 5, 20), 2.5, 4.2, doors=[("side", 1)], ports=2.0, rails=True))          # x = 20 is in the outline
    s.add(funnel(8, 3.2, 2.0, .6, cap="ring", black=1.4).move(0, 0, 4.0))
    s.add(pole(16, .3, .1).move(14, 0, 9)).add(yard(8, .1, 14, 20, down=9))
    s.radar(radar("truss", 5, 1.7), 14, 0, 22)                        # turning part
    s.propeller(propeller(3.4, 4), -50, 2.4, -3.2).rudder(rudder(3.4, 2.6, .3), -54, 0, -.8)
    s.add(rail(h.edge(-56, 55, 60, inset=.15)).both())
    s.add(lettering(h, "631", 47, 1.6, 2.4, shadow="@black")).ensign("ws_us48.png", -56, 0, 7, 3.0, 1.6)
    s.add(crew([(-30, 2, 3.1, 90, "rail"), (-40, -3, 3.1, 200)]))
    return s.finish()
```

## Ship
`Ship(name, length, rig, scheme, paint={role: colour}, hull=h, boot=(lower, upper edge of the dark band), camo=[...], plates=(6, 1.5), rivets=0-1, rust=.35, streak=.4, hungry=.6 (dents between frames), mid=0 (x that goes to the model's centre), gloss=0, hull_opts={}, upper_opts={}, seed)`
- `s.add(part or list, bone=None, label=None, at=(x, y, z))` · `s.mount(gun, x, y=0, z=deck, yaw=0, slot=None|False|"bone", elev=degrees)` · `s.ensign(picture, x, y, z, w, h, wave, sag, yaw)` upper hoist corner · `s.finish()`
- `s.propeller(part, x, y, z)` y > 0: both sides, y = 0: one · `s.rudder(part, x, y, z)` · `s.radar(part, x, y, z, i=0|1)` · `s.turning(part, bone, x, y, z)` any part on any bone
- `s.battery([(x, y, z, yaw, gun part)...port side], lid=lid(), port=port(), hatch=height of the hinge above the port's middle)` broadside that the ironclad animation runs out
- **Roles** (materials): `@hull @bottom @boot @upper @roof @deck @funnel @cap @mast @gun @boat @dark @black @white @red @buff @canvas @wood @spar @rope @tar @brass @steel @glass @lamp @hole @net @chain @gold`; a role's value is `"#colour"`, `"planks #a89 w=.2"`, `"steeldeck #555"`, `"linoleum"`, another role's name, or any kit material text. Every function takes `mat=`.
- **Schemes**: `grey rn1906 rn_dark rn_light victorian white black usn_haze usn_blue usn_ms22 usn_light kure german french russian green`; change single roles with `paint=dict(hull="#...", deck="steeldeck #4a5055")`.
- `camouflage(kind, colours, length, H=30, seed)` for `camo=`: `dazzle measure splinter admiralty baltic band`; or own polygons `(colour, [(x, z), ...], side 1 port | -1 starboard | 0 both)`.
- Flags in art/: `ws_white_ensign ws_blue_ensign ws_red_ensign ws_us34 ws_us48 ws_us50 ws_german ws_germany ws_france ws_austria ws_russia ws_soviet ws_ottoman ws_japan ws_qing ws_spain ws_italy ws_greece ws_portugal ws_netherlands ws_denmark ws_sweden ws_brazil ws_argentina ws_chile ws_peru ws_mexico` (`.png`); more: add a line to `art/ws_flags.py`'s kind of script in your own file.

## Hull
`Hull(length, beam, draught, sheer, bow, stern, rake=1, rake_aft=1, water=(aft, fore), deck=(aft, fore), full=6, ends=(1.5, 1.2), tumble=1, flare=1.7, rise=(x, z), top=None)`
bow `ram straight raked clipper bulb plough` or a table `[(z, metres behind the foremost point), ...]`; stern `cruiser counter round transom ram` or a table. `water`, `deck`: plan at the waterline and at the deck, each end `(length share of the taper, fullness 1.5-3, bluntness .5 round - 1.3 hollow[, width left at the end])`.
- `h.skin()` · `h.deck(mat, drop, x0, x1, z, inset, margin, camber)` · `h.raised(x0, h, setback=[(x, m)], slant, end, x1=None)` forecastle or poop -> `(part, z(x), y(x))`
- `h.patch(x0, x1, z0, z1, out, mat, side)` belt, strake, band · `h.stain(x, z, side, length, width, amount, kind="rust|dirt|salt")` streaks
- places: `h.y(x, z)` half breadth · `h.zs(x)` deck height · `h.edge(x0, x1, n, z, inset)` deck edge points · `h.outline(x0, x1, z, inset)` closed plan · `h.at(x, z, side, out)` points and normals · `h.spots(x, z, side)` 4x4 frames
- on it: `hawse(h, x, z, size, kind="stockless|admiralty|None", sides, rust)` · `scuttles(h, x0, x1, z, step, r, skip=[(a, b)])` · `bilge_keel(h, x0, x1, z, depth)` · `draught_marks(h, x, z0, z1)` · `nets(h, x0, x1, shelf z, heel z, n, l)` torpedo nets and booms · `stern_walk(h, x, z)` · `lettering(h, "D12", x, z, height, mat, shadow, sides, slope)`
- low armoured raft of a monitor: `raft(length, beam, depth, free, point, bow, stern, lower)`; sloping casemate of a river ironclad: `armour_house(outline, h, lean)`
- `shaft(a, b, r, bracket=[points])` · `propeller(d, blades, pitch)` · `rudder(h, l, t, balance, kind="balanced|plate")` · `paddlewheel(r, w)` `paddlebox(r, w)` `sternwheel(r, w)`

## Guns (all face +X, stand on z = 0, return a `Gun`: house, barrels, fixed barbette; `gun.part(elev, yaw)` for guns that never move)
- `turret(plan, h, n, gap, cal, out, kind, front, taper, crown, axis, ports, bags, base, barbette, scale, hoods, rf, extra)`: plan `rn12 rn15 krupp us us16 quad yamato ijn usn5 twin5 box`, a radius (round), or the port half `[(x, y), ...]`; `n` 1-4 barrels, `gap` between them or a list of y; `cal`, `out` calibre and length outside in metres; `kind` barrel `wire krupp modern slim smooth dahlgren rml bl`; `bags=True` blast bags; `rf=(x, half width)` range finder; `hoods=[(x, y)]`
- `opengun(cal, L, kind, h, shield=None|"box"|"round"|"flat", w)` · `casemate(cal, out, r, h, z, arc)` · `aa("oerlikon oerlikon2 bofors bofors2 bofors4 pompom4 pompom8 aa25 flak37 mg gatling")` in `tub(r, h, stand)`
- `torpedoes(n, cal, L, shield)` · `depth_rack(n)` its end at x = 0 pointing aft · `k_gun()` · `hedgehog()` · `barrel(cal, L, kind)` · `port(w, h)` `lid(w, h)` broadside ports

## Houses (outline = closed 2D points: `rrect(l, w, r|(front, aft), n, x, y)`, `oval(rx, ry, n, x, y, k)`, `sym([(x, y >= 0) bow to stern])`, `inset(o, d)`, `h.outline(...)`)
- `house(o, h, z, doors=[("side", 1), ("aft", 2)], ports=step|(step, height), windows=dict(z, w, h, step, want), rails, lean, lip, clutter=.5, slope, skip)`; `solidhouse(o, h, z, lean, lip, slope)` bare; `platform(o, z, t, rails, brackets, r, screen)` decks and wings; `bulwark(o, z, h)`; `conning_tower(rx, ry, h)`; `top(r, h, roof, k)` fighting top
- wall pieces look to +X; place many with `many(part, walls(o, z, step, want="front|aft|side|port|starboard", n))`: `window scuttle steeldoor hatchdoor ladder(h) pipe locker hosebox extinguisher lifering reel sign("NAME", h)`
- `rail(points, h, wires, step, closed, canvas="@canvas", gaps)`; points from `lift(outline, z)` or `h.edge()`; `stair(foot, head, w)`

## Above and on deck
- `funnel(h, l, w, rake, k, cap="ring|admiralty|clinker|crown|None", base, bands, pipes=[(angle, r, height share)], black, stays=[(x, y, z)], casing, taper, flare)`
- masts: `pole(h, r0, r1, bands)` `tripod(h, r, spread, top, forward, r_leg, braces)` `cagemast(h, r0, r1)` `girder(a, b, w, n, r, legs)` `yard(w, r, x, z, down)` `leg(a, b, r)` `aerials(a, b, n, gap, down)` `stay(a, b, r, sag_, both, blocks)`
- sailing rig of ironclads: `shipmast(x, z, H, r, side, yards, shrouds, head="ship|barque", rake, furled)` -> `(part, points)`, `bowsprit(x, z, l, steeve, stem, cat)`, `gaffs(x, z, H, boom, gaff)`
- `radar("truss mattress dish bar cheese yagi dome lantern", w, h)` · `director("mk37 dct hacs krupp ijn rf")` · `lights(d, h, yaw)` searchlight
- `boat(L, stern="transom|sharp", cover, cabin)` + `cradle(L)`, `boat_out(L, h, reach, kind="radial|quadrant|crescent")` in davits, `crane(h, reach, elev, yaw)`, `float_raft`, `raft_can`
- `cowl(h, r, yaw)` `ventpipe` `mushroom` `gooseneck` `hatch` `skylight` `bollards` `fairlead` `capstan` `breakwater(x, w)` `chain(points)` `anchor(kind)` `crew([(x, y, z, yaw, pose)])` poses `stand ease rail point haul sit`
- own shapes: `bx` bevelled box, `spin(profile)` turned, `shell(rings)` walls, `hard(net)` crisp skin, `bars(A, B)` many rods, `line(points)`, `many(part, frames)`, `spot(x, y, z, yaw)`

## Bones (placed for you by `mount`, `propeller`, `radar`, `rudder`, `ensign`, `battery`)
| rig | bones |
|---|---|
| Battleship | hull `locator_Body`; firing turrets `locator_Bgun_Turret_FF`, `_FM` (foremost two on the centre line), `_BB` (last one facing aft), each with barrels `_Barrel_L/M/R`; `locator_Bgun_Turret_BM` and 8 `locator_Side_Gun_*` hold more guns, they do not turn; radars `locator_Radar_BB` (turns), `_FF` |
| DestroyerA | hull `Base`; `GunBTurret` (foremost), `GunATurret` (second), `GunCTurret` (aft), barrels `Gun?CannonL/R`; `PropellerL/R`; `DishA`, `DishB` |
| IroncladA | hull `Body`; `CannonLeftA-C`, `CannonRightA-C` run out, lids `HatchLeftA-C` ..; `CannonFront/Rear*`; `RudderLeft/Right`; flag `FlagBase FlagA FlagB` |

Further mounts stay fixed on the hull. A single firing turret is enough: the unused firing bones wait at it, so the flash comes from there.

| | idle | run | attack | death |
|---|---|---|---|---|
| Battleship | Battleship_Idle_A | Battleship_Run | Battleship_Attack_Left / _Right (frames 0-60; turned out 12-45, recoil about 14) | Battleship_Death_A |
| DestroyerA | Destroyer_IdleA | Destroyer_RunA | Destroyer_Attack_L / _R (0-100; turned out 30-54) | Destroyer_Death |
| IroncladA | Ironclad_IdleA | Ironclad_RunA | Ironclad_AttackL / R (lids open 10-20, guns out 20-80) | Ironclad_Death |

## Tips
- Look with `--ground sea --size 1600x700 --views=56:1.5` (low, like the photographs) and close-ups `--target x,y,z --zoom 5`; the target is in game units: `x * k + off` with `k = 72/L` (battleship, off 3.35-4.5), `108.3/L` (destroyer, off -5.85), `31.2/L` (ironclad, off 0).
- 60 000 - 120 000 triangles. Biggest costs: crew (260 each), nets, boats, scuttles. Wires and rails keep a minimum thickness by themselves.
- Turrets must be able to swing 90 degrees to each side without cutting houses: check frame 20 (battleship) or 40 (destroyer) of the attack.
