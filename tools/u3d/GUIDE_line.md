# Uniforms of Europe and the Americas 1715-1865 (`kit/wear_line.py`)

FIRST VERSION: these functions exist and work; more are being added (tunics, frock and sack coats, greatcoats, kurtka, zouave, hunting shirt, sashes, sabretache, complete sets by name).

```python
from kit import wear_line as W
o = Outfit(Body("average"))
o.worn = .4                                              # 0 parade .. 1 rags: wear, dirt and creases of everything that follows
W.trousers(o, "grey")                                    # always from the inside to the outside
W.stock(o)
c = W.coatee(o, "madder", "blue", lace=dict(m="white", kind="square", length=(9, 6.5), pairs=True), shoulder="strap", cuff=dict(kind="round", bars=dict(n=4)))
W.crossbelts(o)
o.dress(f)
```
**Colours** everywhere: a name (scarlet madder red crimson raspberry rose pink orange aurora blue navy prussian royal cornflower sky light kersey green rifle chasseur grass white cream buff chamois straw yellow lemon black grey pearl pike brown snuff tan butternut plum), `"#rrggbb"`, or a finished material text (`"linen #cfc4a6"`). Lace: gold, silver (metal), any colour (worsted). Belts: white buff natural black brown red.

## Garments (each returns its Cloth c)
| | |
|---|---|
| `breeches(o, color, length=.555, knee="band"/None, tight=False, fall=True)` | knee breeches; `tight=True, length=.96, knee=None` = hussar or riding breeches |
| `trousers(o, color, cut="straight" tight wide peg, stripe=("red", 3), fall=False)` | stripe may be a list, each (colour, cm[, angle]) |
| `waistcoat(o, color, date=1775, flaps, lace, edge, sim)` | 1720 long .. 1800 short; put it on before an open coat |
| `coat(o, color, facing, date=1756, breast="lapels" plain closed, open_=1, turn=True, cuff, collar, lace, edge, pockets, shoulder)` | the skirted coat 1715-1795; `date` rules length, skirts, pleats, cuffs; `turn` = skirts hooked back |
| `coatee(o, color, facing, breast="single" double plastron cutaway, tails="short" mid long none, collar, cuff, lining, turn, lace, buttons, shoulder, edge, pipe)` | short-tailed coats 1786-1845 |
| `jacket(o, color, facing, rows=1 2 3, buttons, hem=7.62, dip, collar, cuff, edge="yellow", lace, shoulder)` | waist jackets: rifles, light troops, US shell jacket (`edge` = braid) |
| `dolman(o, color, facing, m="yellow", rows=14, columns=3 or 5, knot="austrian" small None)` | hussar jacket |
| `slung(o, color, fur, m, side=1)` | pelisse hanging from one shoulder; `pelisse(o, color, fur, m)` the same worn as a coat |
| `stock(o, m, frill=False)` | black stock; a linen text gives a white cravat |

## Parts of a coat
- **collar**: height in cm, or a dict for `stand()`: `height, front, gap=(foot, top), m, pipe, lace, lw, patch=(colour, cm), bars=(lace, cm, number), corner`; with `fall=5` in the dict it is turned down.
- **cuff**: `"round" boot slash brandenburg swedish pointed turned` or a dict for `cuffs()`: `kind, height, m, out, flare, dip, pipe, lace, lw, slit, buttons, bars=dict(m, n, length, w, kind), flap=dict(m, w, h, at, buttons, pipe, bars)`.
- **lace** (loops across the breast): `dict(m, kind="square" bar pointed bastion round, n, length=(top, bottom), h, w, pairs, line)`.
- **shoulder**: `"strap" wings fringe bullion contre scale`, a dict with `kind=` and the parameters of `straps()`, `wings()`, `epaulettes()`, or a list of them.

## Trims for any Cloth c
`placket plastron lapels loops chest_loop turnbacks pocketflap straps epaulettes(o, kind, m) wings seams seam piece overlay braid cordline knotwork(o, c, "austrian", armplace(o, c, side)) furred(o, c, "hem", m, w, l) fringed`. Places on the shell: `around(o, c, angle, z)`, `on_leg(o, c, share, angle, side)`, `ontop(o, c, x, y)`, and `o.front`, `o.on_arm`.

## Belts
`crossbelt(o, side=1, low=-95, z, w, m="white", plate=None)`, `crossbelts(o, m)` (pouch right, bayonet left). `taut(o, points, w, m)` = any strap pulled tight.
