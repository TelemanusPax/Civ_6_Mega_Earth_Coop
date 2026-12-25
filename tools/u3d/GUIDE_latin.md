# Latin America 1500-1950: dress that is no regular uniform (`kit/wear_latin.py`)

For MEXICO, GRAN_COLOMBIA, PERU, BRAZIL, MAPUCHE (and neighbours): peasants, riders, guerrillas, militia, native warriors. Regular regiments: GUIDE_line.md.
All functions take the `Soldier` (GUIDE_soldier.md) or `Outfit` (GUIDE_clothes.md) first and can be mixed with everything there. Lengths in cm, heights as names (`hip`, `knee`) or units (floor .12, knee 3.85, hip 7.0, waist 8.05, neck 10.9).

## A whole man by name
```python
"""MEXICO_M2 Zapatista"""
from kit.soldier import *
from kit import wear_latin as wl

def build():
    s = wl.soldier("zapatista", "Zapatista", seed=1, age=34, beard="moustache", opts=dict(sarape=True))   # clothes, hat, shoes, weapon
    wl.holy_picture(s, s.cloths["shirt"], "guadalupe", y=8, z=9.3, w=7)                                   # add what you like
    wl.facon(s, angle=150)
    return s.done("dry")
```
`wl.soldier(name, title=None, fights=None, seed=0, hat=True, shoes=True, weapon=True, opts=None, **person)`
- `seed` 0, 1, 2 ... gives other colours, faces and pieces: use another one for each man of a group. `opts`: options of the set (table). `person`: who, build, variant, age, hair, beard, female ... as in `Soldier`.
- `hat=None`, `shoes=None`, `weapon=None` leave that away; then call `s.hat(...)`, `s.shoes(...)`, `s.weapon(...)` yourself.
- `s.cloths` holds the garments by name (shirt, trousers, poncho ...), for `s.trim`, `s.pocket`, `wl.patch`, `wl.border` ...
- `wl.wear(s, name, seed=0, **opts)` only dresses a Soldier that you made yourself. `wl.names()` lists the sets; `wl.SETS[name]["hint"]` says what else belongs to it.

| set (second name) | unit | options (first = default) |
|---|---|---|
| arriero | MEX SC | sarape="shoulder" "poncho" None, breeches |
| soldado de cuera (presidial) | MEX MM | hem, coat, facing; also those of `cuera` |
| tlaxcalan; feather warrior | MEX PS | tilma=True, border="red"; those of `escaupil`; those of `feather_suit` |
| insurgent | MEX M1, gun crews 1810-1815 | blanket=True |
| chinaco | MEX RA | sarape=False; those of `chaqueta` |
| zapatista | MEX M2 | sarape=None (True or a material), cross=2 (cartridge belts), coat=False |
| cristero | MEX M3 | picture=True, cross=1; odd seed = farmer in white |
| charro (rural) | officers, Rurales | belts=0 1 2; those of `chaqueta` |
| baquiano | GC SC | worn=False (True: ruana worn, not on the shoulder) |
| comunero | GC MM | cloak_="ruana" "shoulder" None |
| lancer of boyaca; vencedor of boyaca | GC PS, LI | coat, facing; those of `coatee` |
| llanero | GC CV | top="shirt" "bare" "coat" |
| machetero; chulavita | GC M2, M3 | worn="ruana" "saco" "shoulder"; party="crimson" (kerchief) |
| boga | boat crews | |
| chasqui | PER SC | those of `uncu` |
| rebel of tupac amaru | PER MM | worn="poncho" "uncu" |
| inca halberdier | PER PS | kind="chess" "key" "tocapu" "band" "plain", cape_=True |
| montonero; brena fighter | PER M1, RA | load=.8 (bundle on the back, 0 = none) |
| reserve of miraflores; ronda campesina | PER M2, M3 | |
| gaucho lancer; gaucho in bombachas | BRA CV and riders | over="pala" "shoulder" None, style="legs" "skirt"; over=None or True |
| jagunco (canudos) | BRA | belts=1, plate_=True (breast leather) |
| henrique dias company; jangadeiro | BRA PS, raft crews | armour=True False (quilted coat) |
| werken; boroano gunner; lautaro's pikeman | MAP SC, MM, PS | motif="star" "zigzag" "cross" "lines", cape_=False |
| lof levy; ranquel; malon raider (cona) | MAP M1, LI, CV | |
| boleadora hunter; longko; ranquil rebel | MAP RA, M2, M3 | silver=True; worn="manta" "saco" |
| mapuche woman | | shawl=True |

Riders (chinaco, llanero, montonero, gaucho, cona, boleadora hunter) have `fights` = "lancer" or "rider": put them on a horse as GUIDE_soldier.md, Riders, says; on foot give `fights="spear"` or "sword".

## A man from single pieces
```python
def build():
    s = Soldier("Arriero", "staff", "mexican", build="wiry", age=45, beard="moustache")
    wl.trousers(s, "suede #6a4426", length=.62, wide=.7, patches=1)          # inside first, outside last
    wl.shirt(s, "white", sleeve="rolled", open_=8, tuck=True)
    wl.sash(s, "crimson", ends=(30, 22))
    wl.kerchief(s, "indigo")
    wl.over_shoulder(s, wl.woven("jorongo", ground="indigo", accent="ochre"), side=1)
    s.hat("sombrero straw"), s.shoes("huarache"), s.weapon("bullwhip")
    return s.done("dry")
```

## Garments (they return the cloth `c`; `label=`, `seed=` everywhere)
- `shirt(s, mat="white", hem="crotch", sleeve="long", open_=0, collar="turned", tuck=False, under=False, rag=0, holes=0, patches=0, ease=1, buttons="bone", yoke=False)`: sleeve long, rolled, half, short, torn, None; collar turned, band, none; open_ cm at the chest; rag = cm of torn edge, holes 0-.5. `under=True` below a jacket: close, only collar, breast and cuffs.
- `trousers(s, mat="white", length=.93, wide=1, roll=0, rag=0, holes=0, patches=0, fly=False, pockets=False, tie=None, tuck=None, points=0, slits=None)`: length 1 = ankle, .55 = knee; wide .42 tight, 1 loose; roll = cm turned up; tie = ribbon at the hem; tuck=.58 into boots; points = cm of the claws of the llanero's garrasí.
- `calzon(s)` white wide trousers; `drawers(s, length=.8, lace=8)` with lace hem.
- `slit_trousers(s, mat, under="white", open_at=.36, length=.92, wide=.62, under_length=None, buttons="silver", trim=None, lace=0)` open at the side over white drawers; returns (trousers, drawers).
- `bombacha(s, mat, wide=2.3, tuck=None)` pleated gaucho trousers, tuck=.58 for boots.
- `chaqueta(s, mat, style="chinaco", trim, buttons="silver", embroidery=2, open_=1, collar=True, rag=0)`: short jacket; style chinaco, charro, plain (embroidery=0).
- `coatee(s, mat="#2a3a5e", facing="#9b2a22", open_=.5, tails=True, rag=3, holes=.25, missing=.3, patches=1, straps=True, collar=4.6)`: worn-out uniform jacket. `saco(s, mat, open_=.7, lapel=8, pockets=True, rag=0)`: civilian jacket 1870-1950.
- `poncho(s, mat, hem="hip", arm=.52, corner=0, slit=11, fringe_=0, fringe_mats=None, binding=None, collar=0, patches=0)`: arm .3 frees the arms for a gun, .8 = a rider's; corner = cm that the middle hangs lower. `ruana(s, mat, hem="seat")` = open in front.
- `over_shoulder(s, mat, side=1, front=6, back=5.5, fringe_=6)` folded blanket on one shoulder (1 = left); `blanket_roll(s, mat, side=1)` rolled up across the body; `lliclla(s, mat, side=-1, load=1.1)` carrying cloth with a bundle on the back.
- `cloak(s, mat, hem="calf", how="knot", at=0, border=None, fringe_=0)`: tilma, yacolla, hide; how knot, pin (silver pin), open; at = angle of the knot (-62 = right shoulder).
- `uncu(s, kind="chess", hem="knee", belt=None, cell=10.5, red=, dark=, light=, gold=, blue=)` Inca tunic; `loincloth(s, mat, ends="figured", front=47, back=40, band="red")`; `chiripa(s, mat, style="skirt", hem=2.9)`, style legs = drawn up between the legs; `chamal(s)` women's dress of the Mapuche.
- `cuera(s, mat, hem=4.7, trim, size=6.5, layers=2)` quilted hide coat of the presidial soldiers; `escaupil(s, mat, kind="bars", hem="seat", sleeve=None, border=None, thread)` cotton armour, kind bars, diamond, squares; `coselete(s, paint="red", motif="star", hem=5.35, layers=2)` painted hide armour; `feather_suit(s, color, second, bands="wrists")`, bands wrists, half, spots, None.
- `gibao(s)`, `perneiras(s)`, `peitoral(s)` leather jacket, leggings and breast piece of the vaqueiro; `apron(s, hem=4, split=5.7, fringe_=0)` leather apron; `bib(s, mat)` plain breast piece.

## Belts, silver, things that hang
- `sash(s, mat="red", height=9.5, knot=68, ends=(36, 28), fringe_=5)`; `woven_belt(s, pattern, width=6.5, knot=None)` pattern = `wl.woven("chumpi")` or `"trariwe"`; `guaiaca(s, coins=13, rastra=True, metal="silver", pouches=2)`; `frame_buckle(s, angle, z)`.
- `cartridge_belts(s, cross=2, waist=True, missing=.06)`: cross 2 = both, 1 or -1 = one, 0 = only the waist.
- `facon(s, angle=176)` long knife in the belt at the back; `bag(s, angle=-84, w=18, h=20, mt=...)`, `chuspa(s)` woven coca bag, `amulets(s, n=3)`, `crucifix(s, drop=20, size=7, rosary=False)`, `necklace(s, drop, beads=[...])`, `holy_picture(s, c, "guadalupe", y=8, z=9.3, w=8)` (any badge of GUIDE_textile.md).
- `kerchief(s, mat=None, knot=6)` round the neck; `silver_pin(s, angle, z)`, `trapelakucha(s, z=10)`, `sukill(s, z=9.9, y=0)` Mapuche breast silver; `tassel_ring(s, "LLeg", .56, 9, ("red",))` fringe round a limb (LLeg RLeg LArm RArm).
- Free things for `s.weapon(...)`: `wl.conch()` shell trumpet, `wl.quipu()` knotted cords: `s.weapon(wl.conch(), hand="L")`.

## Trimmings on a garment `c`
- `border(s, c, edge="front", kind="wave", mt="silver", r=.16, width=2, inset=1.2)`: kind line, double, wave, loops, greca, zigzag, stitch, stitch2; edge front, hem, cuff, neck.
- `embroider(s, c, motif="scroll", y=0, z=9, size=12, mt="silver", back=False)`: scroll, flower, spray, horseshoe, star, cross. `patch(s, c, y, z, w=10, h=11, mt=None, back=False)`; `fringe(s, c, "hem", 6, mt)`; `threads(s, c, "hem")` loose threads; `rolled(s, c, "cuff")`.

## Woven cloth: `wl.woven(pattern, dirt=.3, wear=.3, **options)` gives a material for every garment
| pattern | what | options |
|---|---|---|
| stripes | any stripes | spec="crimson 3.4 cream 1 indigo 2.2" (colour, cm, repeated), lying=0 |
| saltillo, jorongo | Mexican sarapes: diamond in many colours; plain with bands | ground, red, gold, green, diamond=1; ground, bands, accent, second |
| ruana, andes | Colombia; Peru with figured bands | ground, line, check=0; ground, band, accent, second, bands=3, motifs="diamond hook zigzag" |
| makun, manta, pampa | Mapuche crosses; riders' stripes; borders of the pampa | ground, core, line, columns=2, plain=0; ground, accent, second; ground, accent |
| uncu, chumpi, trariwe | Inca tunic; belts | kind; ground, accent, motif; ground, figure |
| check, paliacate, rebozo | shirts; neckerchief; shawl | ground, line, size=3; ground; ground, light |

Colours: white cream black brown walnut umber grey ash red crimson wine rust orange ochre yellow green olive teal blue sky indigo pink violet tan natural, or "#rrggbb". Motifs: zigzag tooth eye eyes hook ess diamond chain cross wave star bird steps llama man.

## Names that fit
- Hats: sombrero, sombrero straw, charro hat, straw hat, llanero_straw, llanero_hat, corrosca, jipijapa, chupalla, huaso_hat, montonero_hat, andean_hat, montera, chullo, chasqui, inca_crown, inca_helmet, tlaxcala, mapuche_band, mapuche_red, mapuche_feathers, trarilonko, mapuche_helmet, gaucho_hat, gaucho_scarf, jagunco, cangaceiro.
- Shoes: huarache, espadrille, tyre sandal, leather sandal, colt boot, ankle boot, riding boot, bare. People: mexican, colombian, llanero, pardo, quechua, inca, peruvian-mestizo, brazilian, sertanejo, afro-brazilian, mapuche, chilean.
- Weapons: machete, facon, espada_ancha, macuahuitl, chimalli, adarga, cuera_shield, cuera_lance, rejon, llanero_lance, gaucho_lance, mapuche_lance, inca_halberd, star_mace, ball_club, bolas, sling, bullwhip, escopeta, trabuco, arquebus, matchlock musket, brown bess, remington rolling block, winchester 1873, winchester 1894.

## Tips
- From the inside to the outside; belts, bags and cartridge belts last. Sash or belt over a tucked shirt hides the edge. Under a jacket or poncho take `under=True` or `ease=.7`, else the sleeves look like balloons.
- Not two men alike: change `seed`, `patches`, `rag`, `roll`, the hat. Real cloth is off-white and dull; use "#ffffff" and pure colours nowhere.
- A finished man has 180 000 - 290 000 triangles (skin, face, hands and shoes about half). `h=.21` in shirt, trousers, poncho and jackets makes the cloth coarser and nearly halves its triangles.
- Every garment is simulated once (5-15 s) and then kept; do not change numbers without need.
- Look: `python look.py samples/wear_latin.py --arg "what=zapatista:1,chasqui" --views front,back` (name:seed).
