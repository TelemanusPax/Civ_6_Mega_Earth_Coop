# Equipment 1450-1975: `kit/gear.py`

FIRST VERSION: the names below exist now; more items and sets are being added, and the sets are still being checked on men.
Read GUIDE.md and GUIDE_clothes.md first (units, angles, heights). Weapons: GUIDE_firearm.md, GUIDE_blade.md.

```python
from kit.soldier import *
from kit import gear, wear_line as W

def build():
    s = Soldier("Fusilier", "line", "English", variant=3)
    W.trousers(s, "grey"); W.stock(s)
    W.coatee(s, "madder", "blue", shoulder="strap")
    r = gear.wear(s, "napoleonic british", wear=.5)         # one call: the complete set, after the clothes, before s.done()
    gear.hang(s, "powder flask", 60, 7.3, bones="left")      # one more thing, by name
    s.shoes("ankle boot"); s.hat("shako"); s.weapon("brown bess")
    return s.done("grass")
```
Works on a `Soldier` as well as on a plain `Outfit o`. Order: clothes, then gear, then `done()` / `o.dress(f)`.

## Whole sets: `gear.wear(o, "name", wear=.35, **options)`
`wear`: 0 new .. 1 worn out. Returns a dict of what was laid on: `r["pouch belt"]` = (part, P, N) of that strap, to add trims with `gear.cartridges`, `o.string` ... `gear.sets(True)` prints all names with their meaning.

| set | options (default) |
|---|---|
| line 18th century | color(buff) box plate w belt bayonet haversack canteen pack roll |
| apostles | color bottle(#2c2a28) n(12) side match flask belt bag |
| napoleonic british / french / prussian / austrian / russian, line 1840 | color w plate box pack("fur" "painted" "leather" None) pcolor roll over_coat canteen ccolor haversack sabre bayonet cap |
| rifleman 95th | pack canteen horn(green) |
| hussar | color face emblem lace (sabretache) pouch(silver) carbine sabretache belt waist |
| cavalry | color pouch plate carbine belt_plate |
| union infantry | pack roll plate belt box canteen haversack sling |
| union cavalry | sling holster canteen |
| zulu war 1879 | valise coat bayonet bottle haversack pouches(2) |
| boer | color n(8) second belt bottle cloth |
| crossed cartridge belts | color one belt clip(rounds per clip, 0 = single) back pitch L belt_w |
| cossack | tube(ivory) n(9) cloth(colour of the coat) flask belt metal tongues |
| british 1908 | color pack high haversack bottle bayonet tool pouches gas |
| british 1937 | color pack sheet bottle bayonet tool pouches gas holster officer mug |
| german 1914 | color pack storm gas coat spade bottle bag grenades pouches |
| german 1940 | kind("rifle" "smg" "stg" "mg" "officer") y gas pack spade bag bottle grenades coat binoculars |
| french 1915 | color pack blanket musettes bidon bayonet tin |
| austrian 1914 | color pack coat bag spade |
| russian 1914 | color roll bag bottle pouches spade bandolier |
| soviet 1941 | kind("rifle" "smg" "smg43" "scout") roll sidor gas spade bottle grenades buckle("frame" "star") bag |
| ottoman 1915 | color bag bottle pouches roll pack |
| japanese type 30 | color pack bag bottle coat tin |
| chinese 1937 | color bandoliers(0-2) grenades(per side) belt waist roll n bottle bag |
| type 56 rig | color z side bottle |
| us 1917 | color pack bottle bayonet gas suspenders pockets shovel long |
| us 1944 | color kind("rifle" "carbine" "bar" "smg" "officer" "medic" "radio" "bazooka" "para") bag bottle shovel bayonet grenades bandolier |
| us 1956 | color pouches bottles butt pack(None "jungle" "radio") grenades bandolier ammo_belt_ |

## Single things: `gear.make(name, color=None, wear=None, seed=0, **options)` -> Part
Back on the plane x = 0, looking to +X, top +Z, in units. `color`: a word of the tables, `"#rrggbb"` or a material text. `gear.names(True)` prints all with their meaning.
- Leather colours: black brown dark tan natural russet field red buff white ochre grey green pebble rawhide olive. Cloth: khaki web mustard od od7 olive pea jungle green linen white grey feldgrau sand blue black brown horizon natural red tarred sky reed madder yellow splinter.
- z = 0 is the middle of the belt for belt things, the top for things on slings, the middle of the back for packs.

**Pouches** cartridge box, union box, cap pouch, cavalry pouch, k98 pouches, m95 pouches, mosin pouch, mosin pouches, lebel pouch, arisaka pouch, web pocket, bren pouch, ppsh pouch, mp40 pouches, stg pouches, ppsh stick pouch, m1956 pouch, carbine pouch, bar pouch, ak pouch, valise pouch, expense pouch, bandolier pocket, cloth pocket, sabretache.
**Water** canteen union / wood / tin / german / us / british / soviet / japanese, bidon, gourd, calabash, water skin.
**Bags** haversack, bread bag, musette, gas mask bag, gas mask tin (kind ww2 ww1 french japanese), satchel, map case, letter bag, medic bag.
**Packs** knapsack (body fur painted leather canvas; roll, coat, tin), web pack, musette us, haversack us, sidor, assault pack, jungle pack, reserve chute (main=True), radio scr-300 (prc=True), handset radio.
**Tools** mess tin, mess kit, spade (german soviet french bare "us 1910" "us 1943"), tool cover, tool helve, wire cutters, pick.
**On the belt** bayonet (socket sword knife k98 spike), holster p08 / p38 / colt / cavalry / open / webley / web / nagant / tt / nambu / mauser, first aid pouch, belt plate (kind= a word of `gear.PLATES`), crossbelt plate.
**Grenades** grenade (m24 "chinese stick" egg mills mk2 m26 smoke f1 rgd33 rg42 type97 pottery round austrian molotov "jam tin" concussion), grenade bag, mine, satchel charge, dynamite.
**Ammunition** ammo box (30 50 german soviet british), spare barrel, mg pouch, mg drum, rocket bag (kind m6 rpg), gazyrs.
**Powder, match** powder horn, ram horn, powder flask (musketeer round copper curved shell bag), apostle, bullet bag, coil (match, rope, lasso: r, d, color).
**Charms, purses** amulet (square tube horn bundle claw shell disc), medicine pouch, parfleche, sporran (hair leather).
**Archery** quiver (steppe mughal african plains japanese utsubo tube bark), bow case.
**Optics** binoculars (old=True), binocular case, spyglass, compass, whistle, flashlight.

## Putting things on
- `hang(o, thing, angle, z, at=(point, normal), turn, lift, sink, upright, bones, curl, **options)`: thing = name or Part; its back rests on the clothes by itself. bones: back chest low hip left right or a dict of weights.
- `Rig(o, wear)`: `.belt(color, cm, z)`, `.on(name, d)` d = cm along the belt from the front middle (+ = his left), `.sling(side, angle, z, cm, color)` -> P, N, `.put(name, angle, z)`, `.string(name, P, N, n, a, b)` things along a strap, `.dangle(name, P, N, shares)` things hanging down from it.
- `over(o, side, front, back, zf, zb, cm, m, cross)` one brace; `neck(o, z, color, cm)` strap round the neck; `pack_on(o, name, z, strap, cm, style="two" "front" "sling")` pack with its shoulder straps; `blanket_roll(o, color, side, r)`; `cartridges(o, P, N, a, b, pitch, L, clip=5)` rounds in loops along any strap (share 0 = shoulder, 0-.5 down the front); `ammo_belts(o)` linked belts crosswise.
- New soft things: `soft(w, h, d, m, fill)` bag, `sack(w, h, d, m)` tied sack, `roll(L, r, m)`, `fur(part, n, l, m)` - all in cm; `units(part)` brings cm to units.
- Letters and badges: `words("CAL 30", cm)`, `emblem("eagle us", cm)`, `plaque("oval letters US", cm)`.
