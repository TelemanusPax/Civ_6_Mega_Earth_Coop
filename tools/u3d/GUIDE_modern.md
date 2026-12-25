# Army uniforms 1865-1960: kit/wear_modern.py

First version. The names below exist; pictures of all of them are still being checked, so look at yours before you trust it.
Read GUIDE.md and GUIDE_clothes.md first (units, angles, shares, rules). Here: cm for all sizes of trims, units for heights.

```python
from kit.core import *
from kit.figure import Figure
from kit.skin import Body
from kit.garment import Outfit
from kit.limbs import shoe
from kit import wear_modern as W

def build():
    f = Figure("tommy", "Musketman_ArmorA")
    o = Outfit(Body("average"))
    W.legs(o, "sd puttees")                       # trousers first (jackets hang over them)
    c = W.top(o, "sd 1902", chevrons=dict(n=1))   # a jacket with collar, pockets, straps, buttons, seams
    W.belt(o, "gb 1908")
    o.dress(f)
    f.add(shoe("ammunition boot", legs=dict(kind="puttees", color="#766a47")), "boots")
    return f
```

## Garments
- `top(o, name, color=None, **over)` jacket, coat or shirt from `TOPS`; returns the Cloth. `color`: a colour or a cloth text. Every value can be replaced: `top(o, "sd 1902", hem=5.9, straps=None, pockets=[...], collar=dict(fall=6))`; dicts are merged, all else is replaced, None removes a part.
- `legs(o, name, color=None, **over)` trousers, breeches, shorts from `LEGS`. `into`: cm height of the boot, puttee or legging they go into (puttees 44, leather leggings 41, riding boot 41, russian boot 36, jackboot 34, canvas leggings 31, combat boot 27, anklets 22, ankle boot 15).
- `belt(o, name, color=None, z="waist", tilt=0, sign=None, **over)` from `BELTS`; returns a Belt: `b.fit(part, angle)` fastens a thing made in cm on z = 0. `cummerbund(o, mat)`.
- Order: shirt - legs - top - belt. A tucked shirt comes before the trousers, a jacket after them.
- `shirtfront(o, mt, tie=None, bow=False)` what one sees of shirt and tie below an open jacket. `braces(o)`, `bib(o, c)` (dungarees on trousers with waist=8.4).

Values of a top: mat hem ease(chest, waist, hip) straight flare arm sleeve full slack neck shoulder vents split open vee apart belted press folds quilt torn seams lap lapkw placket zip collar tabs pockets straps title cuffs buttons rifle elbows hemline piping badges chevrons armband lapels.
Values of legs: mat waist length ease crotch full slack seat into blouse wings folds torn quilt seams seen fly pockets knees turnup crease band loops stripe buttons.
Pockets are dicts for `pocket()`: `W.B_(y, z, ...)` breast, `W.S_(angle, z, ...)` skirt; `dict(slash=True, at=..., w=..., turn=...)` a slanting opening. `h=0` leaves only the flap.

## Names
TOPS: sd 1902, sd 1915, sd officer, bd 1937, bd 1940, bd open, denim gb, greatcoat gb 1902, greatcoat gb 1939, kd shirt, jungle shirt, kd tunic, indian shirt, kar blouse, jersey, capote 1915, capote 1914, vareuse 1915, capote 1938, vareuse 1938, german 1910, german 1915, german 1936, german 1943, greatcoat german 1915, greatcoat german 1936, austrian 1908, austrian 1915, greatcoat austrian, gymnastyorka 1912, gymnastyorka 1935, gymnastyorka 1943, shinel, telogreika, polushubok, tulup, ottoman 1909, persian 1925, afghan 1930, type 45, type 98, kokumin, new army 1905, nationalist, eighth route, chinese padded, us tunic 1917, us shirt 1916, us shirt 1883, us canvas 1898, us tunic 1898 blue, m41, m41 open, m43, m37 shirt, m37 shirt open, hbt, mackinaw, parka, greatcoat us 1939, mono, guerrera, mexican 1910, peru 1941, colombia 1930, chile 1930, brazil 1932, feb 1944, force publique, force publique blue, zabagna, tribal police, suit jacket, suit jacket apart, work jacket, railway jacket, leather jacket, trench coat, overcoat, shirt, shirt open, shirt rolled, collarless shirt, peasant shirt, sweater, waistcoat.

LEGS: sd trousers, sd puttees, bd trousers, kd shorts, bombay bloomers, kd trousers, jungle trousers, breeches, breeches us, jodhpurs, pantalons, french 1914, golf 1938, german 1910, german 1915, stormtrooper, german 1936, austrian 1908, austrian mountain, sharovary, soviet 1935, vatnye, ottoman 1909, japanese 1912, japanese 1938, chinese, chinese padded, us canvas 1898, us sky blue, us wool, m43 trousers, cargo, hbt, mono, suit trousers, work trousers, corduroys, dungarees, jeans, peasant, cords into boots.

BELTS: gb 1908, gb 1937, sam browne, german 1895, german, french 1903, french 1845, austrian, russian 1914, soviet, soviet web, soviet star, ottoman, japanese, chinese, chinese plain, us 1910, us 1936, us garrison, spanish, latin, chilean, portuguese, police, trouser, cloth, rope.

## Cloth
`fab("serge #6e6242 wear=.4 mud=.5 sweat=.4 dust=.3 dirt=.3 fade=.4 seed=3")`; kinds: serge melton flannel drill hbt denim cord tweed duck poplin padded blanket pelt oilskin, and all of mat.py. `fab(text, color, **opt)` changes colour and values, `tone(text, f)` makes it lighter or darker.

## Trims (o the outfit, c the Cloth)
- places: `on(o, c, y_cm, z)`, `on(o, c, "back", y, z)`, `("round", angle, z)`, `("arm", share, angle, side)`, `("leg", share, angle, side)`
- `pocket(o, c, at, w, h, flap, pleat="box|inverted|bellows", corner, low="straight|point|scallop|wave", dip, button, r, turn, pouch)`, `slash(o, c, at, w, turn)`, `patch(o, c, at, w, h, mt, corner, rag)`
- `collar(o, c, kind="fall|stand", stand, fall, point, spread, gap, mt, hook, piping)`, `tab(o, c, w, h, mt, x, q, shape="rect|slant|point|swallow", side, edge, art)`
- `shoulder(o, c, side, width, length, mt, end="point|round|square|slant", board, piping, button)`, `tag(o, c, spot, part, d)`, `title("GLOSTERS")`, `star(r)`
- `chevrons(o, c, n, side, t, mt, ground, up)`, `armband(o, c, mt, art, side)`, `emblem(o, c, art, t, side, w, h)`; `title_(txt, w, h, ground, ink)` and `band_(txt, ground, ink)` draw a lettered badge or band and return its name
- drawn badges (`BADGES`): us45 us36 us4 us34 alaska cobra redcross ffi cnt chinatag; add your own with `@drawing(w, h, ground)`
- `cuff(o, c, kind="hem|point|turn|band|tab|slit|lace", h, n, button)`, `rolled(o, c, t)`, `seams(o, c, which)`, `rifle(o, c)`, `placket(o, c, z, n)`, `zipper(o, c)`, `lapels(o, c, w)`
- `buttons(o, c, places, kind="gs|star|eagle|pebble|snap|leather|cloth|flat|hole4|hole2", r, mt)`, `fasten(o, P, N, W, part=...)` any small part
- shape: `press(o, c, z, width, gather, blouse)`, `folds(o, c, arms, trunk, legs)`, `torn(o, c, edge, depth, holes)`, `quilt(c, width, depth)`, `fleece(...)`, `furry(o, c, edge)`

## Still missing or weak
Whole sets by name (`wear`), checks in motion and the samples are in work.
