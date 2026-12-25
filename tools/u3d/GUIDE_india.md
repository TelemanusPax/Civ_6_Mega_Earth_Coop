# Clothes of South Asia (kit/wear_india.py)

First version: names and parameters are fixed, looks are still being improved. Read GUIDE_clothes.md first; units as there (cm, heights as names or units, angles 0 front, 90 left).

```python
from kit import wear_india as wi
o = Outfit(Body("average"))
wi.churidar(o)                                             # inside to outside
wi.jama(o, "cotton #ddd5c3", hem="calf", edge="silk #8a1c1c rough=.6")
wi.patka(o, "silk #9c3322 rough=.65", ends="brocade #c9a45a", under="cotton #d8cba8")
o.dress(f)
```
`wi.wear(o, "banduqchi")` dresses a whole man (names in `wi.LOOKS`, follows soon).

| legs | |
|---|---|
| `dhoti(o, style, mat, border, width, length, front, amp)` | styles fighting short soldier maratha long bengali |
| `lungi(o, mat, hem, border, tucked)` `langot(o, mat, flap)` | |
| `churidar(o, mat, t, full)` `shalwar(o, mat, wide, length, cuff, border)` `pyjama(o, mat, length, wide)` | |
| `drawers(o, mat, length, wide, vandyke)` | sepoy shorts with blue teeth, Mavala breeches (length=.56, wide=1.4), drill shorts |

| upper body | |
|---|---|
| `jama(o, mat, hem, tie, edge, pleat, flare, depth, points, sleeve, churi, border)` | returns (upper part, skirt) |
| `angarkha(o, mat, hem, tie, edge, parda, opening, pleat, flare, border, skirt)` | same |
| `bandi(o, mat, hem, sleeve, tie, edge, closing)` `waistcoat(o, mat, hem, open_, edge)` | short jackets |
| `kurta(o, mat, hem, collar, placket, vents, buttons, cuff, pockets, straps, border, belt)` `khaki_kurta(o, ...)` `bush_shirt(o, mat, rolled, tucked, pockets)` | |
| `coatee(o, mat, facing, lace, style="1760"/"1785"/"1800"/"1845", bars, wings)` `alkhalak(o, mat, hem, edge, plastron, lace, collar)` | sepoys, irregular cavalry |
| `chihilta(o, mat, hem, sleeve, size, kind, studs)` `farzi(o, mat, hem, sleeve, collar="fur")` | quilted war coat, open overcoat |
| `choli(o, mat, border)` `nauvari(o, mat, border, pallu)` | women of Jhansi |

| over it | |
|---|---|
| `girdle(o, mat, z, height, folds_)` `patka(o, mat, ends, length, under)` `cummerbund(o, mat, height, side)` | sashes |
| `tail(o, angle, z, length, width, mat, end, ...)` `swag(o, points, width, n, depth, mat, ...)` | any hanging end, any cloth laid in folds along a line |
| `shawl(o, "shoulder"/"cross"/"neck"/"waist", mat)` `ghongadi(o, "shoulder"/"roll"/"cape")` | |
| `necklace(o, drop, r, mat, mats, pendant)` `sepoy_beads(o)` `bazuband(o, side)` `bangle(o, side)` `janeu(o)` | |
| `bells(o, "belt"/"ankles"/"knees")` `chapras(o)` `letter_bag(o)` | runners |

Tools for own garments: `pleats(o, mat, waist, hem, number, flare, depth, gather, points, arc, ragged)` full gathered skirt, `rumple(o, c, k, churi, belt)` small folds (before `o.wear(c)`), `lap(o, c, fn, fade)` second layer with a real edge, `seam(o, points)` / `region(o, ellipse)` / `region_box(o, a, z, w)` for its shape, `patches(o, c, n)`, `bind(o, c, border, width, edges)`, `bow(o, point, length, w, mat)`, `quilted(o, c, size, depth, kind)`, `fur(o, points, r, color)`.
