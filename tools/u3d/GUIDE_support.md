# Machine guns, mounts, anti-tank weapons: `kit/support.py`   (FIRST VERSION - names are fixed, details still grow)

```python
from kit.core import *
from kit.figure import Figure
from kit import support as S

def build():
    gunner = ...            # your man on the rig "MachineGun_Gunner_Armor", dressed, WITHOUT a weapon
    loader = ...            # your man on the rig "MachineGun_Ammo_Armor"
    S.crew(gunner, loader, "vickers", on="mk4")     # gun, mount, belt, box; lays the hands of both men on grips and belt
    return [gunner, loader]
```
The two men stand at the same origin: the game's animations place them. `crew` sets `f.show` (picture: both kneel at the gun) and `f.moves` (idle, run, attack, death).
In the folded state (idle, run) the gunner carries the gun and the loader has the mount on his back, as in the game.

## Weapons: `S.make(name, on=None, **options)` -> `Arm`
`a.gun()` the gun alone, `a.whole()` gun on its mount, standing on z = 0 (both `Part`s in units), `a.marks` places in cm (grip_r, grip_l, muzzle, feed_r, trunnion ...).

| ready now | mount (`on=`) | notes |
|---|---|---|
| vickers | mk4 | paint_, brass, fluted, booster_ |
| maxim | sokolov | style "1910" "08" "24" "1905", paint_, fluted, filler, muzzle, optic; `shield_=False` on the mount |
| mg08, type24 | (sledge, dreifuss: coming) | |
| m1919, m1917 | m2 | |
| m2 (Browning .50) | m3 | |
| hotchkiss, type92, schwarzlose, colt95, zb53, dshk, alfa44 | (their own tripods: coming, same names) | |
| COMING: bren zb26 madsen mendoza | bipod, `on="rest"` | light machine guns |
| COMING: ptrs ptrd boys tankgewehr | bipod, `on="rest"` | use `crew` too |
| COMING: piat bazooka m9 m18 skz | - | `S.launcher(man, helper, "piat")` on the rigs "AT_Crew" and "AT_Crew_Thin_ArmorA" |
| COMING: oerlikon | its own mount | `crew` |

`on` may be a dict: `on=dict(kind="mk4", height=50, paint_="paint #6a5f3c")`.

## People
The crew functions only need the bones of the rig, so any man made with the figure tools fits. Leave the space in front of the belly free (no long pouches). `S.dummy("MachineGun_Gunner_Armor")` gives a grey stand-in for tests.
