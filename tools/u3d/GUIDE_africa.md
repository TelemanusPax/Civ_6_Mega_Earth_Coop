# Clothes of Africa south of the Sahara and Ethiopia, 1500-1960 (kit/wear_africa.py)

State: FIRST VERSION. Names and functions below exist; quality rounds are still running, parameters may gain defaults but not change names.
Read GUIDE_clothes.md first (Outfit, Cloth, heights, angles, cm). Everything here takes an `Outfit o` and returns the `Cloth` objects, so that you can add trims.

## Fastest way: a whole man by name
```python
from kit.core import *
from kit.wear_africa import *
def build():
    f, o, c, skin_ = man("impi", seed=1)          # Figure (dressed), Outfit, {name: Cloth}, skin colour for head and hands
    # head, hands, hat, shoes, weapon: see GUIDE_faces, GUIDE_limbs, GUIDE_hats, GUIDE_headgear, GUIDE_firearm, GUIDE_blade
    return f
```
- `man(name, f=None, body=None, rig="Musketman_ArmorA", tone=None, label=None, ready=True, **options)`; ready=False: not yet dressed on the figure, so you can add trims and then call `o.dress(f)`.
- `wear(o, name, tone=None, **options)` dresses your own Outfit; `names()` all names; `SETS[name]["hint"]` says what hat, shoes and weapon belong to it.
- Options of every set: `seed` (other cloth colours, folds, charms), `ragged` 0..1, plus the colours of its garments (see the function `s_...`).

| people | names |
|---|---|
| SOKOTO | fulani herdsman, hausa gunner, flag bearer, yan baka bowman, rifles of the caliph, fulani horseman, lifida knight, dogarai, hisba watch, sokoto gunner |
| ASHANTI | akwansrafo, asafo musketeer, afena swordbearer, town asafo, hausa force, dagomba horseman, mamprusi knight, kwadwom forest scout, yaa asantewaa's fighter, ashanti elder |
| ETHIOPIA | shifta, tewodros musketeer, gondar spearman, chewa levy, adwa rifleman, oromo horseman, yejju horseman, bajirond sharpshooter, kitet levy, kebur zabagna, arbegnoch, ethiopian gunner |
| LUNDA | pombeiro, lazarina gunner, mwata yamvo swordsman, village levy, garenganze rifle, ox rider, litter guard, chokwe hunter, chiwaya band, baluba youth, trade gunner |
| ZULU | udibi runner, john dunn's gunman, impi, ingobamakhosi, homestead guard, usuthu horseman, zulu royal horse, isigijimi, bambatha rebel, stick fighter, zulu gunner |

## Materials (use the text wherever a material is asked for, through `stuff(text)` in functions of other modules)
`fugu blue|dark|white|brown|red|green|rust` strip-woven cotton; `kente gold|blue|royal|white|black|green`; `adinkra #ground ink=#`; `indigo`, `indigo tied`, `indigo stripes`;
`trade #c c2=# c3=# style=check|stripe|dots|paisley|kanga|plaid|flowers|plain`; `raffia`, `raffia kuba`, `raffia stripes`; `lifida lozenge|checks|stripes #c c2= c3=` quilts; `needle #ground ink=#` rows of needlework; `lembd #velvet ink=#`;
skins `leopard`, `genet`, `cow #c patch=#c cover=.3 fleck=1`, `beast #c under=#c band=#c`; strands `strand #c tip=#c`. All take `dirt=`, `wear=`, `turn=` (degrees).

## Garments
- Sokoto: `riga(o, mt, stitching, sleeves="folded|down|half", hem, panels=(mat, cm), ride)`, `kaftan(o, mt, hem, stitching, ride)`, `tobe(o, mt, hem, rolled, belt)`, `wando(o, mt, cuff)` drawstring trousers, `burnous(o, mt, trim, hood)`, `fulani_tunic(o, mt, apron_)`, `lifida(o, mt, trim)`, `baldric(o, side, colors, tassels, charms)`.
- Ashanti: `smock(o, "fugu blue", hem, stitching, ride)`, `batakari(o, mt, gap, silver, metal)`, `toga(o, "kente gold", shoulder, hem)`, `ntoa(o, z, n)`, `gold(o, "disc beads arms legs")`, `zouave(o, jacket_, trousers, sash, braid)`, `bodice(o, mt)`, `amulets(o, cloth, gap, where)`, `neck_charms(o, drop, kinds=[...])`.
- Ethiopia: `qemis` shirt, `suri(length=.98|.6)` trousers, `shamma(o, "toga|shawl|war|crossed|waist", mt, border)`, `lembd(o, "velvet|lion|sheep", trim)`, `bernos`, `cartridge_belt(o, z, n, "loops|pouches|wide")`, `bandolier(o, side, n)`, `mane_shoulders`, `tunic(o, khaki, ragged)`.
- Lunda: `wrap(o, mt, hem, end, ragged)`, `raffia_skirt(o, z, length)`, `flaps(o, [dict(at, width, hem, mat, paws, tail)])`, `bead_strings(o, drops)`, `bead_belt`, `anklets(o, "copper", n=(legs, arms))`, `rings(o, "LArm", (a, b), n)`, `satchel`, `kapok_charges`.
- Zulu: `umutsha(o, front, back, sides)`, `cow_tails(o, "arms knees")`, `tail_collar(o)`, `kaross(o, "leopard")`, `blanket`, `bravery_beads`, `snuff`, `sleeping_mat`, `tails(o, angles, z, length)`.
- For all: `shirt`, `jacket`, `rags(o, hem, amount, holes)` for `cuts=`, `patches(o, c, n)`, `folds(o, points, width)`, `stitch(o, c, "riga|drum|neck|lembd", y0, y1, z0, z1, color)`, `fur(o, c, length, n, mt)`, `edge_fur(o, c, edge, length)`, `hang_on(o, items, P, N, at)`.
