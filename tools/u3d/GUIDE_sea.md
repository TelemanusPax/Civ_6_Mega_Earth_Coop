# Clothes of Vietnam, Java and Aotearoa (kit/wear_sea.py)

Every garment is one call with an `Outfit o`; it returns its `Cloth` (or Part), so more trims can follow (`o.trim(c, "hem", ...)`, `o.pocket(c, ...)`, see GUIDE_clothes.md).
`wear(o, "name", **options)` dresses a whole man: clothes, belts, pouches. Head, hat, hands, feet and weapons come from the other modules.

```python
from kit.figure import Figure
from kit.skin import Body
from kit.garment import Outfit
from kit import limbs
from kit.wear_sea import *

def build():
    f = Figure("Linh Tap", "Musketman_ArmorA", place=limbs.place())
    o = Outfit(Body("lean", feet=False)); o.b.part.mats = ["skin #b98d62"]
    trousers(o, "cotton #243050", "tucked"); leg_wraps(o, "cotton #243050", ties=None)
    c = linh_tap(o, "cotton #243050", trim="#9c1f1c")          # or all in one line: wear(o, "linh tap")
    sash(o, "cotton #a81f1c", height=10, ends=(26, 20), at=62)
    o.dress(f)
    f.add(limbs.hands("skin #b98d62"), "hands"); f.add(limbs.feet("skin #b98d62"), "feet")
    return f
```
Order: from the inside to the outside. Trousers, kain or skirt, sash below an open jacket, jacket, cross-belts, cloak.
Look at `samples/wear_sea.py`: `python look.py samples/wear_sea.py --arg what=wirabraja`.

## Whole men: wear(o, name, ...)
Options are material texts unless noted; colours of a set are only its defaults.

| Vietnam | options |
|---|---|
| `hoa mai` = `nguyen musketeer` | coat border trousers_ wraps badge sash_ (blue tunic with red border, round badge, leg wraps) |
| `giao spearman` = `nguyen spearman` | coat frock border wraps badge (bordered frock) |
| `tay son` | coat wraps bare=True (red crossed jacket; bare calves) |
| `huong binh` = `village guard` | coat trousers_ bare=True (loincloth instead of trousers) |
| `linh tap` = `tirailleur` | coat (white `"cotton #e4dfd2"`, khaki `KHAKI`) trousers_ sash_ wraps=None (loose trousers) trim bandolier_ |
| `black flag` | coat trousers_ sash_ border badge wraps leader=True (long robe, beads) |
| `can vuong` | coat trousers_ hem sash_=None |
| `du kich` = `ba ba` | coat scarf trousers_ roll |
| `peasant` | coat trousers_ torn seed |
| `montagnard` | tunic=False, basket=False, cloth, and options of highland_tunic |

| Java | options |
|---|---|
| `istinggar` = `mataram` | cloth sash_ trousers_ jacket_ (None = bare chest) |
| `wirabraja` `dhaeng` `patangpuluh` `jagakarya` `prawirotama` `nyutra` `nyutra_hitam` `ketanggung` `mantrijeron` `surakarsa` `bugis` | palace regiments of Yogyakarta: jacket trousers shirt sash kain hose trim; `prajurit` name= |
| `desa guard` = `ronda` | cloth (sarong over the shoulder) jacket_ trousers_ bare=True |
| `laskar` = `diponegoro` | robe hem sash_ shawl=None trousers_ |
| `bulkiyo` | coat shirt_ (open robe over shirt and batik) |
| `regent` = `noble rider` | coat cloth trousers_ (velvet and gold, dodot) |
| `hizbullah` | shirt_ trousers_ sarong sash_ |
| `peta` | mat wraps |
| `pemuda` | shirt_ shorts bare=True torn |

| Aotearoa | options |
|---|---|
| `tutei` = `maori scout` | length and options of piupiu |
| `nga puhi` = `nga puhi musketeer` | cloak_ (kind of cloak) belts |
| `toa` | cloak_ and options of maro |
| `pa defender` | cloak_ over |
| `kingitanga` | waistcoat_ kilt shirt_=None (bare chest) shawl |
| `te kooti rider` | trousers_ belts (number) kilt |
| `pai marire` | shirt_ kilt |
| `gate pa` = `gate pa toa` | waistcoat_ kilt (None = flax rapaki) |
| `parihaka` | shirt_ trousers_ waistcoat_ |

## Garments for all
- `trousers(o, mat, cut, trim, trim_w, roll, stripe, band)` cut: `wide calf knee shorts straight slim tucked breeches` (CUTS); `tucked` ends below the knee for leg wraps or boots. Also any value of `o.legs` (length, ease, crotch).
- `leg_wraps(o, mat, t, turns, ties)`, `sash(o, mat, z, height, ends=(38, 30), at=4, width, fringe, knot)` at = angle of the knot; `ends=(0, 0)` none.
- `shirt(o, mat, hem, sleeve=.96, collar=(3, 6), open_, buttons, pockets=0|1|2|4, roll, tucked, front)`, `waistcoat(o, mat, back, open_, buttons, buttoned, chain, trim)`, `jacket(o, mat, hem, collar, open_, lapels, buttons, cuffs, trim, pockets)`, `undershirt(o, mat)` (only what shows below an open jacket, no simulation).
- `neck_scarf(o, mat="ran", ends, back)`, `bandolier(o, side=1|-1, n=pouches, box, mat, box_mat, size)`, `pouch(w, d, h, mat)`, `buckle(w, h)` (parts in cm for `o.put(part.scale(CM), angle, z)`).
- `band(o, P, width, mat, folds, depth, closed)` folded cloth along points, `loop(o, side, low, z)` points from shoulder to hip, `roll(o, P, r, mat, pinch)` stuffed tube, `fall(o, angle, z, length, (top, bottom), profile, mat, edge, fringe, drop, sway)` cloth hanging down, with `knife(n, depth)` sharp pleats or `soft_folds(n, depth)`.
- `edge_fringe(o, c, "hem", length, mat)`, `patches(o, c, n, mats, seed)`, cuts for torn or shaped hems: `cuts=dict(rag=rag(o, "knee", 6))`, `cuts=dict(low=hemline(o, {0: "knee", 90: 4.4, 180: "calf"}))`.

## Vietnam
- `ngu_than(o, mat, hem, collar, arm, trim, button, cuffs, inner)` five-panel tunic; `giao_linh(o, mat, hem, band, inner, v, trim)` crossed collar; `soldier_frock(o, mat, border, hem, sleeve, open_, badge)` bordered frock (ao nep); `chest_badge(o, c, "勇", r, y, z, back)` characters 勇 兵 南 奮, one or two.
- `ba_ba(o, mat, open_, sleeve, roll, collar, pockets)` farmer's shirt, north and south; `linh_tap(o, mat, trim, collar, cuff, pockets)`; `quilted_vest(o, mat)`; `rice_roll(o, mat, side)`.
- `loincloth(o, mat, front, back, width, fringe)` (front or back 0 = no hanging end), `highland_tunic(o, mat, bands, sleeve=None|.95, chest, stripe)`, `back_basket(o, height, r, lid, load)`.

## Java
- `kain(o, mat, hem, pleats=8, at, lift_front, edge)` batik with the front pleats (wiru); pleats=0 = sarong; soldiers: `hem=4.8, lift_front=6` over `trousers(..., "knee")`.
- `sabuk(o, mat, z, turns, epek, buckle, border, end)` wound sash with belt and ornate buckle; `dodot(o, mat, hem)` the great cloth of nobles; `sampir(o, mat, side, width)` cloth from shoulder to hip.
- `sikepan(o, mat, trim, open_, braid, kris, front)` court and regimental jacket, `surjan(o, mat="lurik rows=surjan")`, `beskap(o, mat, flowers)`: all three are cut out behind for the kris (`kris=False`: straight). `jubah(o, mat, hem, open_, trim)`. `bregada(o, name, **colours)`.

## Aotearoa
- `piupiu(o, length, pattern="chevron|bands|teeth|plain", colors, belt, angles)`, `maro(o, front=62, back=0)` apron, `rapaki(o, hem, tags)` waist mat, `shawl_kilt(o, mat, hem, fringe)`.
- `cloak(o, kind, over="both|left|right", hem, colors, border, dense)` kinds: `pake` (rain cape of flax tags) `korowai` (black tassels) `kaitaka` (broad taniko) `kiwi` `pigeon` (feathers) `dogskin` `blanket` `shawl`. "both" hangs behind the arms and leaves them free for a gun; "left" covers the left shoulder only.
- `flax_tags(o, c, colors, row, gap, length)` covers any cloth c with tags; `bunch(o, R, N, length, mats, shape)` is the engine behind it (tag leaf feather cord strand hair) and `roots(c, row, gap, edge=)` gives the places.
- `waistband(o, "taniko")`, `pendant(o)` hei-tiki on its cord (`hei_tiki(h)` alone is a Part), `f.add(headband(feathers=2), "headband")`, `ear_pendant(side)`, `plume(length, width, color, tip)`.

## Patterned cloth: material texts
`"parang" "kawung" "truntum" "semen" "ceplok"` (batik: ground, light, brown), `"cindhe"` (court silk), `"songket gold=1 kind=velvet"`, `"lurik rows=patangpuluh"` or `"lurik rows=#1d2130:.9,#d8d2c2:.2"` (colour:cm; names in LURIK), `"ran"`=`"check"`, `"plaid"`, `"taniko" "niho"` (Maori borders), `"jarai"` (loincloths) `"ede"` (hems), `"mat"` (plaited), `"whatu"` (twined flax), `"badge text=勇"`.
Colours follow the name: `"parang #2b1d18 #dfcda2 #8a5a30 size=.7 wear=.3 dirt=.3 turn=0 kind=cotton"`. They work in every function here. For your own `o.` calls and parts write `S("kawung ...")`, for belts and borders `along("taniko", width_cm)` (turned and scaled to fit). `S()` also makes plain cloth a little worn (`USED`); write `wear=0 dirt=.1` for new clothes.

## Tips
- Use `top(o, ...)` instead of `o.top(...)`: same options, but no scrap of cloth stays under the chin.
- Closed fronts are not slit: `front=shut(last_button_height, hem)` and `front_edge(o, c, mat, hem)` draw the edge, so nothing gapes.
- Skirts: `soften(o, c)` right after `o.skirt` gives weights that blend between the legs. Short skirts (hem 4.4 to 4.9) move best.
- Wear a jacket over a kain only if its hem is above 7.9, or put it on first: bundles of cloth below a jacket make the simulation burst.
