# Patterned cloth, badges and flags (first version: usable, more names are added daily)

`kit/textile.py` paints woven, printed and embroidered patterns by code, keeps each picture in `build/u3d/cache/textile` and gives a **material name** that every garment function takes. The surface is that of `mat.cloth` (weave, dark folds, worn edges, dirt).

```python
from kit import textile as T
o.skirt("kilt", T.cloth("black_watch"), waist=8.2, hem="knee", pleats=(34, 1.6, 50, 310))
c = o.top("shirt", T.cloth("checked_shirt", colors=["#d8d2c2", "#31477c"], wear=.4), ...)
o.poncho(mat=T.cloth("andean"), hem="crotch"); T.flat_uv(o)      # stripes stay parallel, as woven
```

## Cloth
`T.cloth(pattern, colors=None, base=None, size=None, wear=.25, dirt=.25, turn=0, at=(0, 0), fade=0, relief=1, marks=(), snap=True, **options)` -> material name
- `pattern`: a name (`T.names()`), or a colour `"#7a1f22"` for plain ground under marks. `colors`: list in the painter's order, `None` keeps the pattern's own colour there.
- `base`: wool cotton linen silk brocade velvet felt canvas knit quilt beads leather suede. It also tells the garment functions how the cloth hangs. `size`: cm of one repeat across (default: real size). `turn=90`: upright stripes lie. `at`: shift in cm (round the body, up).
- `T.flat_uv(o)` right after `o.poncho()` or `o.cape()`: the pattern lies flat instead of fanning out.

Names so far: tartans black_watch gordon cameron mackenzie royal_stewart macdonald rob_roy campbell murray fraser macleod shepherd district, `T.cloth("tartan", name="B/24 K4 G20 R/2")`;
stripes(colors, widths) pinstripe telnyashka telnyashka_vdv mattress blanket_red kikoi landsknecht; check(colors, cell, line) gingham buffalo checked_shirt shepherd_check red_check blue_check; madras gamcha gamcha_green khan_ran khan_ran_red keffiyeh shemagh shemagh_green shemagh_sand lurik lurik_blue lurik_green;
tweed tweed_lovat tweed_grey tweed_brown herringbone hodden covert; serape serape_blue serape_brown serape_green saltillo point_blanket andean poncho_indigo poncho_nut poncho_vicuna mapuche mapuche_red mapuche_blue (big=True) inca tocapu.

## Areas (for `areas=[...]` of the garment functions)
`T.belt_zone(z0, z1, material)`, `T.border(hem, width, pattern)` a patterned border along the hem, `(T.yoke(22), "wool #8e1f22")` stepped yoke of the Inca tunic.

## Marks
- `marks=[T.mark(what, at=(angle, height), w=cm, turn, on="trunk|arm|leg", side)]` in `T.cloth`: printed, painted or appliquéd pictures that follow every fold.
- `T.patch(o, c, what, y, z, w, back, turn)` sewn on the front or back of garment c, `T.sleeve(o, c, what, t=.22, a=90, w=7, side=(1, -1))` on the sleeves, `T.armband(o, c, material, t, height, side, what, w)`, `T.picture(what)` material on a uv from 0 to 1, `T.cockade("france", r)`.
- `T.flag(name, hoist=90, wave, droop, pole=(below, above, radius), cut, torn, fringe)` waving flag as a Part (pole up +Z, cloth flies to -X), `T.flag_file(name)` the picture in `art/flags/`.
