# Hands, feet, shoes and boots

`from kit import limbs`. Every function gives a finished `Part` for **both sides**, in the rest pose, with materials and weights. Just `f.add(part, "label")`. (First version of this guide; functions and names stay as they are here.)

```python
from kit.core import *
from kit.figure import Figure
from kit.skin import Body
from kit import limbs
RIG = "Musketman_ArmorA"

def build():
    f = Figure("Line infantry", RIG, place=limbs.place(RIG))        # place(): moves the finger bones nearer to the wrist. Always do this with our hands
    f.add(Body(dict(muscle=.6), feet=False).part, "body")            # feet=False: the shoes bring their own legs up to the calf
    f.add(limbs.hands("skin #b98463", age=.4), "hands")
    f.add(limbs.shoe("buckle shoe", legs="gaiters"), "shoes")
    return f
```
Dressing with `garment.Outfit`: call `o.dress(f)` first, then add hands and shoes. Trousers go **into** boots with `tuck=.55`; shoes with gaiters need nothing below the knee.

## Rigs
All functions take `rig_name=` (default `Musketman_ArmorA`). 340 of the game's 400 people have the same rest pose; the 50 broad ones (`Warrior_ Samurai_ Hoplite_ EagleWarrior_ Teutonic_Knight_ ...`) have other hands and feet, so give the name of your rig everywhere: `place(RIG)`, `hands(rig_name=RIG)`, `shoe(..., rig_name=RIG)`, and `Body(J={b: m[:3, 3] for b, m in limbs.bones(RIG).items()})`.

## Hands: `limbs.hands(skin="skin #b98463", ...)`
| option | |
|---|---|
| `age` 0..1, `muscle` 0..1, `female` 0..1 | sinews, veins, knuckles, creases; slimmer hand |
| `dirt`, `nail="#c98f7c"`, `nail_len` cm | nails |
| `ring="gold"` or `ring=dict(finger="index", material="silver", stone="jade")` | |
| `paint=dict(color="#3a120c", on="fingers|tips|back|all|bands")` | henna, war paint, tattoo bands |
| `gloves="leather #4a3020"`, `style=` | `plain dress work gauntlet mitten mail`; own measures: `t` thickness, `cuff` length, `flare` (cm); `fingerless=True` |
| `side="both"|"L"|"R"` | e.g. a glove on one hand only: add two calls |

Officers: `gloves="cotton #e8e4da", style="dress"`. Cavalry: `gloves="leather #d9c9a0", style="gauntlet"`. Mail mittens: `gloves="mail", style="mail"`.

## Bare feet: `limbs.feet(skin, age, female, dirt, nail, paint=dict(color, on="sole|toes|edge"), lift=0)`

## Footwear: `limbs.shoe(kind, color=None, side="both", legs=None, wear=.4, polish=None, spurs=None, **changes)`
`color` is a hex colour of the upper; `polish` 0 dull .. 1 parade gloss; `wear` 0..1.

| group | kinds |
|---|---|
| low shoes | `buckle shoe` (18th century), `slipper` (babouche), `curled shoe` (Turkish, Persian, Indian), `cloth shoe` (Chinese), `espadrille`, `clog` |
| laced | `ankle boot`, `brogan` (1820-65), `ammunition boot` (1880-1945, hobnails), `service shoe` (US 1917-44), `jump boot`, `combat boot` (US M1943, buckled cuff), `black boot` (1950-70), `jungle boot`, `canvas boot` |
| pulled on | `riding boot`, `soft boot`, `russian boot`, `top boot`, `cavalier boot`, `hussar boot`, `jackboot` (marching boot), `heavy jackboot` (1700 cavalry), `turkish boot`, `persian boot`, `mongol boot`, `kazakh boot`, `chinese boot`, `valenki` |
| soft | `moccasin` (Plains, beaded), `woodland moccasin`, `high moccasin`, `mukluk`, `jikatabi` |
| sandals | `waraji` (straw), `leather sandal`, `thong sandal`, `band sandal`, `roman sandal`, `toe sandal`, `tyre sandal` |

Useful changes (every value of `SHOES`, `MAKERS`, `COMMON` in limbs.py can be given): `height` cm of the shaft; `toe` = `round square blunt almond point wide sharp`; `curl` 0..1.2 turned-up toe; `heel`, `sole` cm; `ease=(ankle, calf, top)` looseness in cm; `soft` 0..1.2 creases; `slouch` 0..1 sagging folds; `topline` = `straight front heart knee`; `turned=(depth, material, flare)` turned-down top; `trim`, `bind` edging; `cap=True` toe cap; `eyelets` pairs; `lace="cotton #2a2019"`; `sock="wool #..."` stocking seen in a low shoe; `metal="brass"`; `skin="skin #..."` under sandals; `soles=dict(mat=..., nails="hob", tread=True)`.

`spurs="steel"` or `spurs=dict(metal="brass", leather="leather #1c1511", rowel=1.5, points=10, neck=3.2, guard=4.4, chain=True)`.

### Over the shoe: `legs=`
`gaiters` (black, to the knee), `long gaiters` (white, over the knee), `half gaiters`, `spats`, `anklets` (canvas, 1940), `canvas leggings` (US laced), `leather leggings`, `puttees`, `leg wraps` (linen with cords), `kyahan` (Japan).
A name, or `legs=dict(kind="puttees", color="#7d7049", height=40, tapes=3)`. All values: `LEGDEF`. Without shoes: `limbs.legwear("puttees", color)`.

### Own details
`b = limbs.boot("riding boot", "#2a1810")` gives the unfinished `Boot` in **centimetres** of the left foot (x to the toes, y to the little toe, z up, origin on the ground under the ankle). Then
`b.straps(points, w=1.8, metal="brass", at=9)`, `b.band(z)` points round the shaft, `b.flank(zs)` points on the outer side, `b.loops()`, `b.laces(...)`, `b.spur(...)`, `b.add(own part)`, `limbs.buckle(limbs.Surface(b.base), at, along)`, `limbs.studs(P, N)`, `limbs.tassel(at)`, `limbs.fur(...)`, and at the end `f.add(b.done(), "boots")`.

## Bones
| bone | belongs on it |
|---|---|
| `Pelvis Spine1 Ribcage` | trunk; belts and pouches on Pelvis, cartridge boxes and packs on Ribcage |
| `Neck Head` | hats, hair, beard, glasses on Head |
| `LShoulder LArm LArmTwist01 LForearm` | sleeves, epaulettes (Shoulder), shields strapped to the forearm |
| `LForearmTwist01 LForearmTwist02` | wrist end of the sleeve, cuffs, bracelets, gauntlets |
| `LHand`, `LFinger11-13` thumb, `21-22` index, `31-32` other three | `hands()` does it |
| `LLeg LLegTwist01 LShin` | breeches, knee pads, shaft of boots |
| `LFoot LToe1` | shoes; the ball of the foot bends at LToe1 |
| `CapeTop Cape2 Cape3 CapBottom` | cloaks, coat tails at the back |
| `Inven_R_Hand Inven_L_Hand` | things held; use `f.hold(part, "WeaponPrimary")` |

## Animations (look.py --anim)
| rig | idle | run | attack | death |
|---|---|---|---|---|
| `Musketman_ArmorA` | `Musketman_IdleA` | `Conquistador_RunFwdA` | `Musketman_Shoot` | `Redcoat_DeathA` |
| `Redcoat_ArmorA` | `Redcoat_IdleC` | `Redcoat_RunFwdA` | `Redcoat_AttackA` | `Redcoat_DeathA` |
| `Infantry_ArmorA` | `Infantry_IdleD` | `Infantry_StrafeFwdA` | `Infantry_ShootAndReload` | `Infantry_DeathB` |
| `Spearman_ArmorA` | `Spearman_IdleA` | `Spearman_RunFwdA` | `Spearman_PokeAttack` | `Pikeman_DeathA` |
| `Warrior_ArmorA` | `Warrior_IdleA` | `UnitHeavy_Run_2HandedAxeA` | `Warrior_AttackMeleeB` | `Warrior_DeathMeleeA` |
| `Archer_Armor_02` | `Archer_StandingIdleA` | | `Archer_FireArrowStraightA` | `Scout_DeathA` |
| `Cossack_ArmorA` (rider) | `Cavalry_IdleD` | `Cavalry_RunFwdB` | `Cavalry_AttackA` | `Cavalry_DeathB` |

## Tips
- Look at feet with `--target RFoot --zoom 4`, at hands with `--target RHand --zoom 5`.
- A pair of shoes has 12-40 thousand triangles, hands 15 thousand. For a crowd: `shoe(..., fine=1.2, na=28)`, `hands(tris=4000)`.
- Results that take long are kept in `build/u3d/cache/limbs`; the second build is quick.
