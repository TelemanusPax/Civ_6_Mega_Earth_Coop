# Artillery kit: `from kit.gun import *`

Guns from 1450 to 1960. Read GUIDE.md first. In a gun file **every length is in centimetres**, also for `box tube plate beam ...`; the rig function at the end makes units of it.
Muzzle +X, left +Y, up +Z. A **barrel** has x = 0 at the rear edge of its base ring (modern: breech face), bore axis y = z = 0. A **carriage** stands on z = 0, its axle over x = 0.
Three steps always: **barrel** -> **carriage** -> **rig function** (returns a Figure; put the crew beside it in a list: `[gun, man, man]`).

## Two complete unit files
```python
"""FRANCE_FC Grande Batterie: Gribeauval 12-pounder of 1765."""
from kit.gun import *

def build():
    olive = painted("#53562f", wear=.6)                                        # oil paint on wood
    b = barrel("french", 211, 12.1, bronze("#a8824c", patina=.06, tarnish=.3)) # style, length, calibre, metal
    b.relief(cypher("N"), 40, size=19, h=.6)                                   # crowned N 40 cm from the base ring
    b.relief(ribbon("LA FURIEUSE", 3.4), 160, size=6.5, h=.45)
    C = field_carriage(b, "bracket", axis=112, trail=250, wheel_=dict(d=152, spokes=14, wood=olive), track=150, wood=olive, travel=48)
    return field_gun("Gribeauval", b, C, elev=3)
```
```python
"""ETHIOPIA_AR Kagnew Battery: 105 mm howitzer M101."""
from kit.gun import *
O = "paint #5a5f43 wear=.4 dirt=.45 rough=.6"

def build():
    b = rifle(236, 10.5, [(0, 13), (40, 13), (40, 11.4), (120, 10), (120, 9.2), (228, 7.6), (228, 8.4), (236, 8.4)], O, trun=(66, -15))
    breech(b, "wedge", 36, 30, 33, back=12)                    # block l, w, h
    cradle(b, "box", 4, 180, 24, 13, straps=4)                 # from x, to x, width, height
    cylinder(b, 30, 176, 0, 17, 6.4, front="flat", rear="flat")# above the barrel (z = 17)
    C = modern_carriage(b, "split", axis=112, track=178, L=305, elev=22, wheel_=dict(d=98, width=22, rim=48, tread="bar"), shield_=dict(kind="small", z1=158), seats=2)
    return modern_gun("M101", b, C)
```
Samples: bo_greatbombard (stacked barrel, bed), fc_gribeauval, fc_zamburak_gun (swivel gun, loose Part without a rig), ar_french75 and ar_25pdr (carriages built by hand from the pieces), **ar_types** (12 ready guns made with `modern_carriage`: m101 m114 longtom zis3 ml20 krupp c155 m37 pak36 pdr2 coast skoda305; `from samples.ar_types import m114; b, C = m114()`).

## Rigs, bones, animations
| function | game model | use for |
|---|---|---|
| `field_gun(name, b, C, elev=3, play=.25, mud=.4, earth="#6b5a44", scale=1, show=None)` | FieldCannon_A | two wheels and a trail before 1900 |
| `bombard(name, b, C, mud=.4, earth=, scale=1, shift=0, show=None)` | BombardCannon | beds, ship and fort carriages, mortars; `shift` (cm) moves all forwards so that the crew has room |
| `modern_gun(name, b, C, elev=None, mud=.35, earth=, scale=1, show=None)` | ArtilleryA | guns with recoil system; elev None = `C.elev` |

| bone | what sits on it (the functions do this for you) |
|---|---|
| FieldCannon_A `stand` | carriage without wheels; the run lifts the trail 20 degrees round the axle |
| `cannon` | barrel and elevating screw; pivot solved so that the trunnions stay in their sockets; `play` = share of the game's nodding |
| `leftWheel` `rightWheel`, `main` | wheels, pivot = hub; `main` rolls everything back in the attack |
| BombardCannon `Main` | barrel and bed (recoil together); `FX_Cannon` at the muzzle |
| `WheelsFront` `WheelsRear` | axles 0 and 1 (more axles sit still on `Main`); `Root`: what stays on the ground (`C.ground`) |
| ArtilleryA `Artillery_Body` | carriage, shield, sights, `b.fixed` (cradle, cylinders) |
| `Artillery_Barrel` | tube, breech, brake; recoils 43 cm along itself; turned to `elev` |
| `Artillery_Hatch` | swinging block of `breech(b, "screw")`, hinge = `b.hinge` |
| `Artillery_LeftWheelRotate` / `Right` | wheels of axle 0; `Root`: `C.ground` |

Idle / run / attack / death: FieldCannon_IdlePoseA, FieldCannon_RunA, FieldCannon_AttackA, no death (use idle) - BombardCannon_IdleA, BombardCannon_RunFwdA, BombardCannon_AttackA, no death - Artillery_IdleA, Artillery_MovementPushSlowed, Artillery_AttackA, Artillery_DeathB.
Check: `python look.py FILE.py --anim FieldCannon_RunA --frames 0,6,12`.

## Barrels before 1880
- `barrel(style, length, cal, mat, **changes)`: style french british napoleon mountain howitzer carronade mortar renaissance siege ottoman indian chinese malay bombard. Changes: `walls` (six outer radii in calibres), `at`, `muzzle`, `swell` (tulip bell cup ring collar lip plain), `tail` (button knob ball vase acorn dome flat cone socket none), `base`, `trunnion` (place 0-1, None = none), `drop`, `handles` (None plain dolphin tiger dragon ring), `vent` (None plain patch pan shell), `rings` [(place 0-1 or -calibres from the muzzle, kind, width, height)], kinds band ring astragal ogee ogee2 cove double groove; `chamber=(d, l)`, `rough=.3` (forged), `trun_d`, `trun_l`, `depth`, `seg`, `soft`.
- `stacked(spec, r, cal, mat, posts=16, chamber=, depth=.85, uneven=0, rough=0, trun=)`: zones from breech to muzzle for great bombards and hooped iron guns: `[("disc",9), ("posts",13), ("flange",8), ("band",25), ("smooth",60), ("ring",4), ("step",5), ("hoops",120,14,1.12), ("taper",80,.8)]`; `b.zones["band"]` = places for friezes.
- `Barrel(line, cal, mat, trun=)`: any turned outline [(x, r)]; `outline(knots, rings)` lays mouldings on a line.
- On the barrel: `b.r(x)`, `b.add(part)`, `b.put(part, x, angle)` (part modelled on z = 0), `b.relief(shape, x, angle=0, size=, h=, up="fwd|back|left|right|top")`, `b.band(shape, x, n=0, size=, gap=.06)` (gap=0 joins a vine), `b.face(shape, r, angle, size)` on the muzzle face, `b.trunnions(x, d, l, drop)`, `b.handles(kind)`, `b.vent(kind)`, `b.loop()` breeching ring, `b.sight()`, `b.part()` = loose Part with the trunnions at the origin.
- Sculpted ends: `muzzle_beast(b, "tiger"|"lion"|"dragon"|"makara", size=1, long=None, fine=1)` open mouth round the muzzle; `tail_fist(b, size=None)` (Si Jagur; barrel with tail="none"); `mug_breech(b, l=None)` old breech-loader with loose chamber (tail="none").
- Metal: `bronze(color, patina=0 in use..1 old monument, polish=.4, tarnish=.35, rough=.36)`; iron barrels: `"castiron"`, `"iron dirt=.5"`, `"rust"`.

## Reliefs (Shape = a drawing in swelling lines and areas)
`fleur() crown("royal|imperial|mural|coronet") arms(charge, n, kind="heater|french|oval|baroque") eagle(heads, wings="up|down|napoleon", crowned) wreath() cypher("GR", crowned="imperial", laurel=True) sun() lion_and_sun() star(n) crescent() tughra(name) palmette() trefoil() vine() cloud() lotus() bubri() grenade() cannons() anchor() broad_arrow() beast("lion|tiger") dragon() ribbon("NAME", width) writing("TEXT", font="CJK|Devanagari|Bengali|Ethiopic|Javanese") arabic("نص")`
Own drawings: `s = Shape(); s.line(points, width(s), h=1); s.area(outline(s), h=.6); s.disc(c, r); s.circle(c, r, w); s.add(other, at, scale, turn, flip); s.both()`; `cut=True` engraves. On flat wood or iron: `relief(shape.fit(size), on_plane(origin, right, up), h=.8, mat=)`.

## Wheels (axle along Y, outer side +Y)
- `wheel(d=150, spokes=14, width=7.5, felloe=9.5, dish=4, hub=(40, 29), tyre="hoop|strakes", wood=, iron=, hub_kind="wood|steel", spoke=(4.2, 6.2), felloes=0, ornament=None)`; `solid_wheel(d=95, width=14, planks=3)`; `truck(d=36, width=11, cast=False)`
- `disc_wheel(d=90, width=24, rim=42, tread="lug|bar|block|rib|smooth|solid", n=22, disc="dish|cone|flat|spokes", bolts=8, holes=0, paint=, fine=1)`, `tyre(...)` alone. `fine=.55` halves the triangles for guns with many wheels.

## Carriages before 1880 (each returns a Carriage `C`: `C.add(part)`, `C.add(part, "ground")`, `C.trun`, `C.wheels`)
- `field_carriage(b, kind="bracket|block|iron", axis=112, x=2, trail=250, wheel_=dict(...), track=150, wood=, iron=, t=, front=44, depth=, slope=9, travel=0, axle=(16, 17), screw="cross|wheel"|None, chest_=False, eye=True, tools=True, hooks=True, chain_=True, bucket_=True, plates_=True)`; axis = height of the trunnions, trail = axle to trail end.
- `bed(b, length=430, width=110, beam_=(30, 34), back=70, axis=110, elev=4, wheels="solid|spoked|truck|rollers"|None, wheel_=, axles=(.18, .8), saddles=4, lash=2, wood=AGED, stop=True, ball_=None, sides=None)`: timber bed for bombards; wheels None = lies on the ground.
- `truck_carriage(b, axis=None, steps=4, wood=AGED, trucks=(front d, rear d), elev=2, metal=False, rear=True, breeching=True, quoin_=True, tools=False)`: ship, fort and garrison guns.
- `slide_carriage(b, length=230, z=34, slope=5, kind="carronade|cheeks", rollers=True)`; `mortar_bed(b, angle=45, metal=False, wheels=None|"truck", base=0)`.
- `swivel(b, h=20, base="socket|spike"|None, tiller=0)` fork for `b.part() + swivel(b)`; `camel_saddle(l, r, hang, wood=, leather=, pad=, trim=)`.
- `limber(kind="chest|bolster|steel", wheel_=, track=150, wood=, iron=, pole=250, mat=)`: a Part, pole to +X.
- Pieces: `cheeks transom axletree elevating_screw towing_eye cap_square saddle lashing quoin chest(l, w, h, lid="roof|flat|round")`.

## Guns after 1880
- `b = rifle(length, cal, steps=[(x, radius), ...], mat, trun=(x, z))`; `breech(b, "wedge|vwedge|screw|nordenfelt|krupp|armstrong|recoilless", l, w, h, side=-1, back=)`; `brake(b, "single|double|slots|ports|pepper|t|funnel|rollers", l=, r=)`; `cradle(b, "box|trough|sleeve", x0, x1, w, h, z=, straps=)`; `cylinder(b, x0, x1, y, z, r, front="dome|nut|flat|rod", rear=, bands=2, yoke=True)`; `b.fix(part)` = tilts with the gun but does not recoil.
- `modern_carriage(b, trail, axis=100, x=0, L=250, wheel_=, track=150, elev=12, mat=, shield_="flat", heavy=None, gap=None, spread=26, end=14, equil=None|"front|upright", seats=1, sight_="panoramic|telescope", twin=0, bogie=0, jack=False, apron=False, tools=True, cranks=2, legs="box|tube", base=None)`: whole carriage fitted to barrel, breech and cradle (call it after them). trail: `box` (field guns 1890-1930), `open` (two girders, 25-pounder), `pole`, `split` (howitzers, anti-tank), `three` (2-pounder), `pedestal` (coast, ship), `tripod` (recoilless), `bed` (siege howitzers). wheel_ with `rim=` gives rubber tyres, else spoked wheels.
- Shields: `shield_=` None, `"flat|square|step|arch|low|saw|small"` or `dict(kind=, w=half width, z0=, z1=, hw=half opening, zc=its lower end, hood=closed above, x=, lean=, top=(z, degrees), wings=(y, degrees), holes=[hole("rect|round|hex", y, z, w, h)])`. By hand: `shield(outline, holes, x, lean, ...)`.
- Pieces for `C = Carriage((x, z))`: `brackets box_trail split_trail spade platform pedestal tripod seat strut sight handwheel gear stencil(text, at, right, up, size)`; wheels: `C.wheels.append((wheel_part, (0, y, z), True, 0))`. See samples/ar_25pdr.py.
- An early breech-loader (Krupp, Armstrong) is `rifle` + `breech(b, "krupp")` on `field_carriage(b, "iron")` with `field_gun`.

## Tools, ammunition, earthworks, small ironwork
`sponge(L, cal) worm(L, cal) handspike(L) linstock() bucket(d, h) shot_pile(cal, n, kind="square|triangle|row") stone_ball(d) shell(cal, kind="he|shrapnel|ap", case=) case(cal, L) crate(l, w, h, text=, open_=, load=) rope_coil(r, turns)`
`gabion(d, h, seed) fascine(L, d) sandbags(n, rows, bend=radius, gap=(y0, y1, from row)) parapet(l, h, d, gap, sill) palisade(l, h, d, gap=(y0, y1)) floor(l, w)`: add with `C.add(part.move(...), "ground")`, front to +X.
`studs(points, normal, d, kind="dome|flat|hex|square|rose|nut|boss") along(points, step) strap(points, up, w, t, nails=) hoop(center, axis, w, h) ringbolt(at, normal, d) cord(points, r) chain(points) hook threaded handwheel(d) gear(r, w, a0, a1) turned([(x, r)..]) rod(points, r) beam(a, b, w, h, mat) slab(upper, lower, t)`
Finishes: `painted("#hex", wear, fade)` paint on wood, `"paint #hex wear=.4 dirt=.4"` on steel, `AGED` bare old timber, `IRON` black ironwork; `dab(part, "mud"|"soot", fn)`; the rig functions add mud from below.

## Tips
- Decide axis (trunnion height), wheel diameter, track and trail first, from the real gun; the rest follows.
- `WARNING modern_carriage: the breech reaches ..` in the output: raise `axis` or lower `elev`.
- Paint for wooden wheels is `painted(...)`, not `"paint ..."`. Give the barrel to the carriage function only after all reliefs and rings are on.
- Budget: a relief costs 1-6k triangles, a spoked wheel 14k, a rubber wheel 13-20k, rope lashings 6k each. Make `cell=` larger or drop `tools`, `bucket_`, `chain_` when a gun passes 120k.
- `h` of a relief: about 4 % of its size; more looks like dough. Arabic, Chinese and Indian letters are real text: check the spelling.

## Still missing or weak
- `modern_carriage` guns with four or more tyres pass 120k triangles (ml20, longtom); use `fine=` or `tread="smooth"`. A second axle does not turn in the run.
- No disappearing coast carriage, no railway gun, no gun on a truck, elephant howdah or raised Bengal ox platform; no loads for pack mules.
- Not looked at in close-up yet: `mug_breech`, the `malay` style with tiller, `limber("steel")` from behind, `recoilless` on a tripod, trails `open`, `pole` and `tripod`.
- `muzzle_beast` takes about 3 seconds and ignores `b.L` for soot; the dragon's face is busier than old Chinese castings.
- The French 75 and the 25-pounder were built before `modern_carriage`; both are good, but for variants copy ar_types.
