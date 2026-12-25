# Clothes of the Plains, the Tlingit and the American frontier (kit/wear_plains.py)

First version: the functions below work now, names will stay. More garments (Tlingit, frontier, whole sets) are added next.

```python
from kit.core import *
from kit.figure import Figure
from kit.skin import Body
from kit.garment import Outfit
import kit.wear_plains as W

def build():
    f = Figure("Hunkpapa", "Musketman_ArmorA"); o = Outfit(Body())
    W.leggings(o, "stroud #23304e", strip_="lakota")                # from the inside to the outside
    W.breechcloth(o, "stroud #8c1d1f")
    c = W.war_shirt(o, upper="#2f5a78", lower="#c9a13a", fringes="hair")
    W.choker(o); W.breastplate(o, medal="silver")
    o.dress(f)
    return f
```
Every function takes the Outfit `o` first and returns the Cloth (garments) or the Part (ornaments). Widths and lengths in cm, heights as names or units, angles in degrees, like garment.py.

## Materials (usable in every garment function once the module is imported)
`"buckskin #c9ab7c"` (deer hide, options paint=#colour:low:high,... stain grease wear dirt) `"hide #a98358"` (thick, moose or elk) `"rawhide #d5bd8a"` `"stroud #8c1d1f"` (trade cloth) `"calico #8a2a2c pat=sprig|dots|stripe|pin|check|plaid|paisley c2=#.. c3=#.. size=3"` `"blanket #e4dcc6 bars=#1c2a55:5.0:5.6,..."` (stripes between heights) `"pelt #3a281c"` (ground below fur) `"strand #.."` (hair, thongs) `"card #.. tip=#.."` (tufts).
`W.beads(style, w, l, pal, kind="bead"|"quill")` gives a material for a piece of w x l cm. Styles: lakota steps bars cross blocks diagonal bands feather floral rosette plain. Palettes `W.PAL`: lakota blue kiowa comanche crow quill whitequill floral night red tlingit, or your own colours (ground first).

## Garments
- `war_shirt(o, hide, upper, lower, strips, pal, kind, strip_w, fringes="hair|hide|twisted|ermine|None", bib_, bib_shape, rosette, hem="natural|straight|fringed", z, tabs, sleeve, ease, sides)`
- `leggings(o, mt, top, length, ease, strip_, pal, kind, strip_w, flap, fringes, fringe_l, at, garter, heel, bars)`
- `breechcloth(o, mt, front, back, w, z, ribbon, edge, fringes, selvedge, belt)`

## Ornaments
- `breastplate(o, rows, cols=2|4, L, z, medal, tail)`, `choker(o, rows, spacers, shell)`, `claws(o, z, n, collar)` bear claws, `otter(o)` otter-skin breast ornament, `necklace(o, z, r, mats, strands_)`, `peace_medal(o, mt, r, z, cord, y, kind="medal|concho|plate")`
- `armbands(o, t, w, mt, fringes, trailing, style, pal)`, `bandolier(o, side, mt, pal, bag, strap_, fringes)`, `sling(o, side, low, z, w, mt, trim_)`

## Trims for any garment `c`
- `strip(o, c, line, style, w, pal, kind, edge)` beaded or quilled band along a line; lines: `over(c, y, z0, z1)` over the shoulder, `limb_line(o, c, t0, t1, angle, side, "arm|leg")`, `edges(c, "hem")`
- `fringe(o, c, line, length, "strand #c2a273", gap, twist)`, `cutfringe(o, c, "hem|cuff|front", length, hide)`, `locks(o, c, line, length, ...)` hair locks, `disc(o, c, y, z, r, pal)` rosette, `bib(o, c, ...)`
- `fur(o, c, length, n, color, tip)` hair on any cloth, `furedge(o, c, "hem", length, color)`, `furroll(o, points, r, length, color)`

## Tips
- Hides are heavy: `h=.15` (coarser cloth) is enough and quicker.
- Skin colour: `o.b.part.mats = ["skin #9a6243"]` before `o.dress(f)`, or the head builder's `P.skin`.
