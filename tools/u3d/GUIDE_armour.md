# Armour: kit/armour.py

Plate, mail, lacquer, scale, quilted and slat armour, 1450-1900, worn over the clothes of an `Outfit` (read GUIDE_clothes.md first).
Every set is **one call that takes the Outfit `o`**, put on after the clothes and before belts, sashes and slings. Helmets are in GUIDE_hats.md and GUIDE_headgear.md, shields and swords with the blades.

```python
from kit import armour as ar
o.legs(...); o.top("coat", ...)            # clothes first
s = ar.cuirass(o, "french")                # then armour
o.sash(...); o.dress(f)                    # then belts and sashes, last dress()
```
Plates are rigid: each is bound to one bone or a fixed mix, only cloth and mail bend. Lengths are cm, heights units or names (`"waist"`), angles 0 front, 90 left / outer side, 180 back.
Functions return a **Suit** (`s.plates["front"]`, `s.forms["trunk"]`) or, when the armour is a garment, the **Cloth** (so `o.trim`, `o.collar`, `o.buttons` work on it).
Colours: any material text of mat.py, of headgear.py (`mail`, `inlay`, `cloth pat=...`) or of this module (see Materials).

## Europe
| call | what |
|---|---|
| `cuirass(o, style, **over)` | breast and back. Styles: `french` (Napoleonic steel, brass scales, red lining with white edge; also Spanish coraceros), `austrian` (black, front only), `prussian` (Garde du Corps, brass border), `russian` (black, red cord), `brass` (Mexico, Brazil), `pikeman` (1640, broad tassets), `brandenburg` (the same in black), `harquebusier` (pistol-proof dent), `jamestown` (about 1607), `peascod` (1580, Tercio), `almain` (1520-50, conquistador) |
| overrides | `m` material, `waist neck shoulder` heights, `drop` (front point), `belly` (peascod), `ridge puff flange roll` cm, `rope` (roped edge), `rivets=(step, r, material)`, `border=(width, material)`, `lining=(cloth, edge)`, `straps="scales|plated|leather|None"`, `belt=(width, material)`, `fauld=` hoops, `tassets=dict(...)`, `dent=(z, angle, size)`, `back=False` |
| `gorget(o, m)` | steel collar over breast and shoulders |
| `pauldrons(o, m, lames=5)`, `vambraces(o, m)` | shoulders, closed arm plates (`upper elbow lower=False` to leave out) |
| `tassets(o, lames, length, a=(from, to))`, `fauld(o, n)` | thigh plates (to the knee: `length=52, lames=13`), hoops below the waist |
| `mail_shirt(o, m, hem, sleeve, brass=3, collar=0)` | riveted mail, real rings along the edges; `brass` = hem of brass rings. Cloth |
| `mail_collar(o)` | mail cape over neck and shoulders |
| `brigandine(o, m, front="buckles")`, `jack(o, m)` | rivets in threes on velvet or leather; canvas with trellis cords. Cloth |

## Islamic world, Central Asia, India
| call | what |
|---|---|
| `mail_and_plate(o, style=)` | `bagtar` (India, Bukhara, Iran), `krug` (Ottoman sipahi disc), `behterets` (many small lames), `yelman` (few large plates). Cloth, plates in `c.suit` |
| `char_aina(o, m, size=1, sides=True, straps=True)` | the four mirrors, gold inlay, over mail or quilt |
| `bazuband(o, hand="mail ..." or "velvet ..." or None)` | arm guards |
| `kneecaps(o, mail=...)`, `greaves(o)` | knee plates with mail, shin plates |
| `nails(o, m)` | Indian "coat of ten thousand nails", with plates |
| `mirror(o, r, z)` | round breast and back plate (Kazakh, Mongol) |

## East and South-East Asia
| call | what |
|---|---|
| `tosei(o, color, lace, style="kebiki|sugake", dou_=, mon=)` | whole samurai armour; Takeda red: `color="#7a1a12"`. `parts="suneate haidate kote dou kusazuri sode"` |
| `okashi(o, color, mon=("gold", "disc", 11))` | plain armour of the ashigaru |
| `dou kusazuri sode kote haidate suneate` | the same pieces one by one |
| `qing(o, color, border, sleeves=None)` | Eight Banners brigandine: jacket, flaps, shoulder guards, groin flap, mirror |
| `scale_coat(o, m, base, size, shape)` | scales on cloth or leather (Vietnam, Java): `shape` round point leaf square fish |

`mon` / `paint` figures: disc ring diamond takeda bar bars stars well cross sun circle_bar crescent shield crest, or your own `fn(x, y) < 0`.

## Americas, Africa, others
| call | what |
|---|---|
| `slats(o, paint=...)` over `hide_coat(o)` | Tlingit rod and slat armour woven with cord, painted crest; moose hide tunic; `coins=12` |
| `leather_cuirass(o, m, lames=0, collar=5)` | Mapuche hide cuirass; Paik: `lames=5, collar=0, sleeves=4, bosses="brass"` |
| `quilted(o, ties=4)` | ichcahuipilli, escaupil, padded smocks. Cloth |
| `lifida(o, colors="sokoto|kano|bornu|mamprusi")` | patchwork quilt armour of the rider. Cloth |

## Materials
`"plate #a3a29e rough=.25 wear=.4 scratch=.5 rust=.12 hammer=.4"` armourer's steel (dark colour = blackened) · `"urushi #7a1a12 wear=.4"` lacquer · `"lacing #1d2a4d w=.55"` silk cords · `"quilted #d6ccb0 size=4 shape=diamond|square|lines|hoops colors=#a,#b tile_=11"` · `"rawhide #6a4a30"` · `"mail #8f8c86 size=.72"` · `"inlay #75726e gold=#d9a441 size=.9"`.

## Building your own
- `F = Form(o, "trunk"|"neck"|"arm"|"leg", side, gap)` smooth stiff shape over all that is worn; `F.at(s, a, lift)` -> points, normals. s = height, for the arm the share 0 shoulder .. 1 wrist.
- `S = Suit(o, "label", weights)`; `patch(S, F, s0, s1, angle, width, ...)` a curved plate, `boss(S, F, s, a, r)` a round one, `lames(...)` laced rows, `lamellae(...)` small plates, `S.stamp(part, P, N)` many copies of a small part, `S.done()` puts it on.
- A Plate: `p.at(u, v)`, `p.line(edge, inset)`, `p.dots(edge)` rivets, `p.spots([(u, v)], part)`, `p.roll(edge)`, `p.border(edge)`, `p.lining(edge)`; edges are bottom top left right.
- `studs(o, cloth, step_, head)` rivet heads all over a garment; small parts: `dome rosette buckle tile triplet`; `emblem(F, fn, s, a, size)` flat figures.
- Weights: `trunk_w(o)`, `hang_w(o)`, `arm_w(o, side)`, `leg_w(o, side)`, or a bone name.

## Status
First version: names and parameters above work. Looks, triangle counts and defaults are still being improved.
