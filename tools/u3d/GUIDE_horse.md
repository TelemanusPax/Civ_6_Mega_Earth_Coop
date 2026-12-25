# Horses and camels (kit/horse.py, kit/camel.py)

`from kit.horse import *` gives everything (core, mat, all functions below). A mount is a `Figure`: `h = horse(...)`, dress it with methods, `return h`.
**All places are in the horse's own frame: +X to the head, +Y to its left side, +Z up, ground at 0, 1 unit = 13.46 cm.** The rig faces -Y; `h.put()` turns the parts for you. Never use `h.add()` for tack.
(First version: horse.py works; camel.py, horse armour and war paint follow and are marked "soon".)

## A unit file
```python
from kit.horse import *

def build():
    h = horse("Dragoon horse", "warmblood", "chestnut", face="blaze", legs="HL:sock HR:sock", mane="loose", tail="banged")
    lt = h.leather = hide("#2a1a12", "#8a7350")                        # leather for all tack from now on (stitch colour)
    h.bridle(lt, "brass", "curb", cross=True, bosses="brow cheek", reins="hand")   # reins="neck" for a horse without rider
    h.saddle("dragoon")                                               # saddle, girth, stirrups at the feet of the game's rider
    h.cloth([(-3.8, 0), (2.6, 0)], None, fabric("#23305a", border=[(.1, .34, "#d8b04a")]), .06, hem_z=[(0, 8.2), (1, 9.4)], corner=.8)
    h.roll(-2.4, 4.2, .46, "wool #5a5f66")                            # cloak behind the saddle
    h.breast(mat=lt); h.crupper(mat=lt)
    h.show.update(ground="grass", view=(-55, 8))
    return h
```
Order matters: things laid on later lie over the earlier ones (cloth under the saddle first, then saddle, then sheepskin, then belts).

## horse(name, breed, coat, face, legs, patches, mane, tail, side=-1, hooves, shod, size, seed, detail, eye, ribbon, **shape)
- breed: warmblood thoroughbred arabian andalusian barb akhalteke heavy steppe mustang mule donkey
- coat: bay brightbay darkbay chestnut liver black grey darkgrey white palomino dun grullo roan blueroan cream, or `dict(like="bay", base="#...", belly=, points=, mane=(a, b), dapple=0-1, roan=0-1)`
- face: words out of star strip blaze snip bald. legs: `"FL:sock HR:stocking"`, `"all:half"`; F/H fore/hind, L/R; coronet pastern half sock stocking high
- patches: tobiano overo leopard blanket (spotted ones get dark spots)
- mane: loose long short wild roached plaited none. tail: loose long short thin banged docked high tied mule plaited none. ribbon: material of the bows. side: the mane falls right (-1) or left (1)
- shape factors (1 = normal): neck barrel chest hips bone head muzzle jowl ears hoof; amounts (0 = none): crest croup withers dish roman fat feather shag. size 1 = 170 cm at the withers

## Tack (methods of the mount)
| call | what |
|---|---|
| `bridle(leather, metal, bit="curb", w=.17, noseband=True, brow=True, throat=True, cross=False, face=False, bosses=(), rosette=None, tassels=None, plume=None, halter=None, reins="neck", rein_w=.13, front=None)` | bit: curb snaffle ring spade bosal war none; bosses: "brow temple cheek nose forehead"; rosette: a Part for them; tassels: colour, or list of ((x, y, z) in head cm, length, colour); halter: rope material; reins: neck, hand, a point or None; front: material of the browband |
| `reins(to, w, mat, start, both, knot)`, `plume(c, h, metal, kind)` | alone |
| `saddle(style, colour, leather, metal, stirrup, hang, girth, **own)` | hussar dragoon english mcclellan stock charro gaucho turkish moroccan persian mughal mongol qing cossack african japanese plains pack. colour: velvet, cloth or paint. stirrup=False: none. hang=2.7: hanging leathers for a horse without rider. own: any entry of `SADDLES[style]` |
| `stirrups(kind, mat, leather, start, feet, w, hang)` | iron ring brass shovel slipper wood hooded box abumi |
| `girth(x, top, w, t, mat, off, slant, buckles)`, `belt(o, normal, w, t, mat, off, label)` | band under the belly from saddle to saddle; closed band anywhere, `o` = a point inside the body, `normal` = its plane |
| `breast(start, y, w, mat, ornament, fork, neck, tassels=(colour, n, length))` | ornament: a Part such as `heart(.34)`, `boss(.3, .1, petals=8)` |
| `crupper(start, w, mat, sides, tassels, hang)` | sides: cross straps over the croup |
| `cloth(line, drop, mat, t, hem_z, off, folds, wave, both, corner, lean, start, fur, ...)` | any cloth over the back, see below |
| `sheepskin(line=(-2, 2), hem_z=10.6, c, tufts, teeth)` | fleece over the saddle, teeth: colour of a saw-tooth edge |
| `holsters(mat, cap, at, to, r, butt, lace)`, `bag(at, w, h, d, mat, flap, straps, both, badge)`, `roll(at, length, r, mat, ends, straps, lace)`, `lariat(at, r)` | load; `roll(-2.4)` lies on what is there |
| `strap(points, w, t, mat, off, label, both, sides)`, `lay(part, point, along, off, both=True)` | a strap over the skin through points; a small part put flat on the skin next to a point |
| `put(part, label, bone)` | own part in the horse frame. Without bone or weights it moves with the nearest skin |
| `arch(x, h, w, t, shape, lean, mat, trim, knob)`, `pad(rows, mat)` | build your own saddle: arches and a cushion |

`cloth`: `line` = rows (x along the back, 0 or degrees the side is turned to the tail (+) or head (-)) from back to front; the lower edge by `hem_z` rows (place 0-1, height over the ground) or `drop` (length);
`corner` radius (rear, front), `lean` rows (place, shift along the back) for slanting ends, `start` where the side begins (0 = one piece over the back), `folds`, `wave`.

## Materials
- `hide(c, stitch, wear, rough, line, studs, dirt)`: leather with a seam or nails along its edge.
- `fabric(c, kind, border=[(from, to, colour)], teeth=(from, depth, width, colour), pattern=dict(kind=, size=, colours=[...]), quilt=dict(size=, shape="square|diamond|lines", thread=), dirt, wear)`; kind: wool felt cotton linen silk velvet canvas fleece fur; colour "gold"/"silver" = metal lace.
  Patterns: stripes bands checks plaid diamonds chevron zigzag kilim tribal patchwork flowers stars dots leopard tiger. They need cloth made by `cloth`, `sheet` or `band`.
- Small parts: `buckle boss heart tassel(length, r, mat, cap) bell_(r, mat) wire_ring chainlinks(P, l, r) stirrup(kind) fringe(P, length) pelt locks`.

## Rider (other builders): numbers in the horse frame, size 1
Rig `Cavalry_Armor_A` faces +X and stands at the same origin (`at=h.rider_at`; the horse's own turn is done by the stage). Seat 13.15 high at x -0.2.
| animation (rider / horse) | pelvis | left foot | right foot | left hand | right hand |
|---|---|---|---|---|---|
| Cavalry_IdleE / UnitHorse_IdleC | .15 -.06 14.2 | 1.23 3.2 10.07 | .88 -3.19 9.77 | 1.55 1.42 14.99 | 1.48 -1.98 17.41 |
| Cavalry_CombatA / UnitHorse_CombatIdleA | -.68 -.7 13.48 | .96 2.33 9.34 | -.25 -3.72 8.93 | 4.51 -.2 15.41 | 2.14 -1.85 16.77 |
| Cavalry_RunFwdB / UnitHorse_RunFwdB | -.79 0 13.85 | .51 3.51 10.08 | .52 -3.24 9.91 | 3.48 .61 14.81 | 1.92 -1.34 15.16 |
| Cavalry_AttackA / CavalryHorse_AttackA | -.67 -.76 13.46 | .96 2.33 9.34 | -.25 -3.72 8.93 | 2.93 .81 13.91 | 1.72 -1.27 16.0 |
These are the ankles; the soles are 1.35 lower and .5 further forward (`Horse.FEET`), there the stirrups are. Death: rider `Cavalry_MountedDeathC`, horse `UnitHorse_MountedDeathC`.

## Bones of the horse (all named skin_*)
| bone | what belongs on it |
|---|---|
| spine3 | saddle, stirrups, holsters, rolls (rigid things on the back) |
| spine1, spine2, pelvis | rear of blankets, crupper; bags behind the saddle follow by themselves |
| neck1, neck2 | mane, neck armour, neck ornaments |
| head, jaw | bridle, bit, plume, chanfron |
| tail1-5 | tail |
| scapula_, hip_, knee_, ankle_, ball_, toe_ + FL FR BL BR | legs; hooves on toe_ |
Animations: idle UnitHorse_IdleC, UnitHorse_BreathingB; ready UnitHorse_CombatIdleA; run UnitHorse_RunFwdB; attack CavalryHorse_AttackA; hit CavalryHorse_ReactA; death UnitHorse_MountedDeathC.

## Tips
- Look at the horse with `--views=-55:8,-90:4,180:12` (left side is -90). Close-ups: `--target skin_head --zoom 4`.
- A horse alone has 60 000 triangles, full tack 20 000 - 60 000 more. `detail=.8` makes the skin coarser.
- The skin is kept in build/u3d/cache; a new body shape takes some 20 seconds the first time, then it is quick.
