# Units: how to put a soldier, a rider or a gun crew together (`kit/soldier.py`)

One file per unit: `army/<CIV>_<SLOT>.py` with `build()`. The design sheet `design/<CIV>.json` says what it must look like; `tools/units/ref/<CIV>_<SLOT>.jpg` is the picture it will be shown next to.

```python
"""BENGAL_MM Barqandaz: matchlock man of the Nawab's army, 1740"""
from kit.soldier import *

def build():
    s = Soldier("Barqandaz", "musket", "Bengali", variant=2, age=35, build="lean", beard="moustache", hair="black, to the neck")
    s.legs("dhoti", "cotton #e3dac6", length=.55, ease={0: 5, .3: 8, .55: 7}, crotch=12)      # clothes from the inside to the outside, see GUIDE_clothes.md
    c = s.top("angarkha", "cotton #d8c79c", hem="knee", flare=14, ease=dict(chest=2, waist=1.5), sleeve=1, arm=(3, 2.5, 1.5))
    s.trim(c, "hem", "silk #8c2f22", 1.6)
    s.sash("waist", 11, "cotton #9b2f24")
    s.shoes("curled shoe", "#7a4424")                 # GUIDE_limbs.md; s.shoes("bare", dirt=.5) for bare feet
    s.hat("turban bengali", color="#e8dfca")          # GUIDE_hats.md (Europe, settlers, modern armies), GUIDE_headgear.md (all others)
    s.weapon("toradar", sling="cotton #9b2f24")       # GUIDE_firearm.md, GUIDE_blade.md: by name, straight into the right hand
    s.weapon("dhal", hand="L")                        # shields go on the left arm
    return s.done("dry", frame=0)                     # body, face, hair, hands, feet, hat; ground and picture
```

## Soldier(name, fights, who, build, seed, hair, beard, variant, age, female, skin, eyes, ...)
- `fights` decides skeleton and animations (idle, ready, run, attack, death). The word is in the design sheet (`moves`):

| fights | for |
|---|---|
| `musket` | matchlocks and muskets with ramrod, irregulars: aims, fires, rams |
| `line` | drilled line infantry with fixed bayonet: musket at the shoulder, volley |
| `rifle` | rifles and submachine guns 1870-1970, crouching |
| `hunter` | long rifle, kneels to fire (`stand` = fires standing) |
| `sniper` | modern low stance: carbine, assault rifle, commandos |
| `pistol` | field glass in the right hand, pistol in the left |
| `spear`, `pike` | spear, halberd, polearm in both hands |
| `spear_shield` | short spear and shield |
| `sword`, `knife` | one-handed sword, club, machete, axe, left hand free |
| `sword_shield`, `club_shield` | with a shield on the left arm |
| `two_hand` | sword held with both hands |
| `axe` | long axe or heavy club swung with both hands |
| `two_blades` | a weapon in each hand |
| `bow`, `crossbow`, `throw`, `sling` | shooting and throwing |
| `staff` | staff, lantern pole, spear carried across the body (scouts) |
| `fists` | unarmed or a small thing in the hand |
| `rocket` + `rocket_helper`, `mgun` + `mgun_helper` | teams of two: GUIDE_support.md |
| `crew_left`, `crew_right`, `crew_bombard`, `crew_artillery` | men at a gun, see below |
| `tank_gunner` | man in the hatch |
| `rider` | fires a carbine from the saddle |
| `sabre` | gallops and cuts |
| `lancer` | charges with lance (or sword), reins or shield in the left hand |
| `horse_bow` | shoots a bow from the saddle |

- `who`: people or nation from GUIDE_faces.md; `variant` 0-9 = different persons. `build`: average lean wiry strong heavy old boy woman, or `dict(muscle=.6, fat=.2, ...)`.
- **All functions of the clothes kit work directly on the soldier**: `s.top s.legs s.skirt s.cape s.poncho s.mantle s.tight s.puttees s.collar s.cuffs s.trim s.flat s.pocket s.row s.buttons s.lace s.frogs s.belt s.sling s.sash s.hang s.neckcloth s.put s.string s.beads ...`
- `s.hat(name, color=, trim=, badge=, plume=, ...)`, `s.shoes(kind, color, legs=, ...)`, `s.hands(gloves=, ring=, paint=)`, `s.weapon(name or Part, hand="R"|"L", how=, scabbard=, ...)`.
- Anything else: `s.add(part, "label", "Bone")` (places in the rest pose), `s.put(part, angle, z)` hangs it on the clothes.
- `s.done(ground, anim="ready", frame=0, view=(-30, 6), lens=85)` finishes. `anim` = the pose of the gallery picture (`ready`, `idle`, `attack`, ...), `view` = (azimuth, elevation); choose what shows the unit best and echoes the historical picture.

## Riders
```python
def build():
    h = horse("Horse", "arabian", "grey", ...); h.bridle(...); h.saddle("mughal", stirrup=False); ...; h.stirrups("iron", hang=None)     # GUIDE_horse.md, reins="hand"
    s = Soldier("Sowar", "lancer", "rajput", ...); ...; s.done()
    return mounted(h, s, "dry")
```
(`from kit.horse import *` for the horse; `from kit.camel import *` for camels.)

## Guns with crew
```python
    g = field_gun(...)                                 # GUIDE_gun.md
    a = Soldier("Rammer", "crew_left", ...); ...; a.weapon(sponge_staff_part, how="pike"); a.done()
    b = Soldier("Gunner", "crew_right", ...); ...; b.done()
    return crew(g, a, b, "mud")
```
Bombard: one man with `crew_bombard`; artillery (carriage with shield): one man with `crew_artillery`. `crew()` puts them at the game's places, so they push the gun, load and brace with it.

## Working
- `python look.py army/X_MM.py --views hero,left,back` shows it; `--anim attack --frames 0,20,40`, `--anim run`, `--anim death` (the words of the table above work); `--target Head --zoom 5` for the face, `--target Pelvis --zoom 2.5` for the gear.
- `python shoot.py sheet X_MM X_LI X_CV X_SC --name mine` makes one picture for four units: historical picture, front, back, face, run, attack. Use it to judge your work next to the art.
- The first build of new clothes takes up to a minute (cloth simulation), then they come from a cache; change colours, trims and gear freely.
