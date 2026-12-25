# Hand firearms 1500-1965: `kit/firearm.py`

First version, all names below exist and work. One call makes a finished gun, one call puts it into the hands.

```python
from kit import firearm as fa
gun = fa.make("brown bess", sling=True, bayonet=True)     # a Part in units: trigger hand at the origin, muzzle to +X, up +Z
fa.give(f, gun)                                           # into both hands of a Figure, in every animation
```

## The names (each `make(name)`)
- **Flintlock**: brown bess, short land, india pattern, charleville (1777 / An IX), charleville 1763, potsdam, russian 1808, light dragoon carbine, baker, jaeger, kentucky, trade gun (Northwest gun), dane gun, lazarina, blunderbuss, jezail, miquelet, ottoman tufek, caucasian rifle, moroccan musket, persian rifle
- **Matchlock, wheel lock**: matchlock musket (with fork rest), arquebus, tanegashima, toradar, persian matchlock, omani matchlock, chinese matchlock, tibetan matchlock, istinggar, wheel lock carbine
- **Percussion**: springfield 1861, enfield 1853, lorenz, minie, mississippi, percussion musket, hawken
- **First breech-loaders**: snider, trapdoor springfield, sharps carbine, spencer carbine, martini henry, remington rolling block, henry, winchester 1866, winchester 1873, winchester carbine, hammer shotgun, coach gun, dreyse, chassepot, gras, mauser 1871, berdan
- **Bolt action**: gewehr 88, hanyang 88, gewehr 98, k98k, mauser 1893, vz 24, smle, lee enfield no 4, lee metford, mosin 1891, mosin 91/30, mosin m44, carcano, mannlicher 1895, arisaka 38, arisaka 99, springfield 1903, enfield 1917, krag, lebel, berthier
- **Self-loading**: garand, m14, m1 carbine, sks, ak, stg44, fal, g3, m16, thompson, sten, mp40, ppsh, pps-43, mp18, uzi, bren, bar, mg42, mg34, dp-27, lewis, madsen
- **Handguns** (one hand): flintlock pistol, dragoon pistol, french pistol, percussion pistol, wheel lock pistol, ottoman pistol, caucasian pistol, colt navy, colt army 1873, webley, nagant revolver, colt 1911, tt-33, browning hp, beretta 1934, luger, mauser c96
- `fa.MODELS[name]["note"]` says who used it; `fa.SAME` holds other spellings (teppo, long rifle, tokarev ...).

## make(name, sling=None, bayonet=None, **options)
- `sling`: `True`, a material (`"leather #6b4527"`, `"canvas #8a8262"`), or `dict(mat, wide=3.4, sag=7, buckle="brass", swing=.8)`.
- `bayonet`: `True` (the one that belongs to the gun) or a name of `fa.BAYONET`: plug socket short french enfield springfield mosin baker jaeger yataghan gras lebel smle hooked no4 arisaka mauser seitengewehr butcher m1905 m1 knife ak carcano kukri.
- Every value of a model can be given anew, lengths in **centimetres**: `barrel=99` (length), `wood="walnut #5a3820 gloss=.2"`, `furn="brass"` (butt plate, guard, pipes, bands), `metal=` (lock), `bmat=` (barrel, e.g. `"damascus #5d574f"`), `butt="kentucky"` (see `fa.BUTT`), `cheek=True`, `rear_sight=`, `fore_sight=`, `keys=[..]`, `patch=dict(kind="round")`.
- `decor=`: ornaments of a region on the finished stock: jezail ottoman persian omani caucasian moroccan toradar teppo wheel hide. Own ones: `extra=[lambda w: fa.tacks(w, [(x, z), ...], .4, "brass"), lambda w: fa.wrap(w, 20, 30, "wool #8e2323"), lambda w: fa.inlays(w, [("star", x, z, size, turn)], "silver")]` (x from the breech, z from the bore line, cm).
- Own materials: `"curly #8a4a1e"` (striped maple), `"damascus #5d574f"`, `"engraved #c9a24a"` (scrollwork in brass, silver, steel).
- `gun.marks`: grip, left, muzzle, butt, trigger, swivel1, swivel2 (they move with the gun, for smoke, hands, cords).

## give(f, gun, side="R", label="gun", point="WeaponPrimary", fit=True, anim=None)
Lays the gun along the line between both fists of the game's animation. With `fit` it does so in every animation that is played, and the left hand comes to the fore-end of short guns. The skeleton stays the game's own. A second pistol: `side="L", point="WeaponSecondary"`.

## Rigs and animations
| for | rig | idle | run | attack | death |
|---|---|---|---|---|---|
| matchlock, musket | `Musketman_ArmorA` | Musketman_IdleA, IdleD | Conquistador_RunFwdA | Musketman_Shoot | UnitMedium_ProjectileDeathFlyBackA |
| line infantry with bayonet | `Redcoat_ArmorA` | Redcoat_IdleC (musket at the shoulder) | Redcoat_RunFwdA, Redcoat_MarchFwdA | Redcoat_AttackA (loads, fires) | Redcoat_DeathA |
| skirmisher, hunter | `Ranger_ArmorA` | Ranger_IdlePoseA | Ranger_RunA | Ranger_AttackA | Scout_DeathA |
| rifle 1890-1950 | `Infantry_ArmorA` | Infantry_CombatIdlePoseA, IdleD | Conquistador_RunFwdA | Infantry_ShootAndReload | Infantry_DeathA |
| assault rifle, submachine gun | `Modern_Infantry_Armor_01` | Infantry_IdleD | Infantry_StrafeFwdA | Infantry_GunBurstSights, GunBurstHip | Infantry_DeathB |
| special forces | `SpecOps_ArmorA` | Shooter_IdleB | Shooter_RunFwdA | Shooter_Attack | Infantry_DeathB |
| carbine on horseback | `RoughRider_ArmorA` | Cavalry_IdleD | Cavalry_RunFwdB | Cavalry_AttackA | |

The weapon point sits on the bone `Inven_R_Hand` (left hand: `Inven_L_Hand`, point `WeaponSecondary`). A gun on the back goes on `Spine1`.

## Example of a unit file
```python
from kit.core import *
from kit import firearm as fa, limbs
from kit.figure import Figure

def build():
    f = Figure("95th Rifles", "Ranger_ArmorA", place=limbs.place("Ranger_ArmorA"))
    ...                                                   # body, clothes, hat
    f.show = dict(ground="grass", anim="Ranger_AttackA", frame=8)
    fa.give(f, fa.make("baker", sling="leather #1d1916"))
    return f
```
