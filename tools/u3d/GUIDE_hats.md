# Hats, caps and helmets (kit/hats.py): Europe, the settler nations, all modern armies, 1450-1970

(First version; names below work now, more are being added every hour. `python -c` is not possible, the kit needs Blender: use look.py.)

```python
from kit import hats
part, cover = hats.make("tricorne", color="black", trim="gold", plume="red", wear=.4, fit=(FACE["width"], FACE["depth"]))
f.add(part, "hat", "Head")          # part: units, rest pose, already skinned to "Head"
# cover = dict(front=, side=, back=) in head centimetres: give it to the hair function
```
- `color trim badge plume wear` are the same for every hat. Colours: a name (`black white cream red scarlet crimson garance blue navy sky horizon cornflower green rifle yellow orange brown tan buff grey fieldgrey pike khaki drab olive sand maroon straw`), `"#7a1f22"`, or a whole material text (`"leather #4a2f1c"`). `gold`/`silver` as trim are metal lace.
- `plume`: one colour, or bands from the root to the tip: `"white:.6,red"` (white up to 60 %, then red). On felt hats: ostrich feathers `"white+red"`, or `"eagle"`, `"pheasant"`, `"cock"`, `"hawk"`, `"turkey"`, `"heron"`.
- `cockade="blue,white,red"` from the middle outwards; `cockade=False` none. `chin="strap" | "scales" | "chain" | None`.
- `wear` 0 parade .. 1 worn out. `seed` changes folds. `detail=.5` fewer strands of fur and hair (cheaper).
- Every option in the docstring of the maker can be given: `hats.make("shako", height=20, top=12)`. `print(hats.HATS[name][0].__doc__)`.
- Names are found by parts of words too: `make("cuirassier 1870")`.

## Names
felt hat, cavalier hat, musketeer hat, capotain, round hat, slouch hat, campaign hat, hardee hat, sombrero, bowler, top hat, straw hat, boater
tricorne, bicorne
shako + french, french voltigeur, french grenadier, french line, french cover, stovepipe, rifles, belgic, austrian, prussian, prussian cover, jager, russian, russian grenadier, american, mexican, colombian, peruvian, peruvian hussar, brazilian
bearskin + british, coldstream, grenadier, scots greys, old guard, gunner, officer, spanish; busby + chasseur, hussar brunswick, totenkopf, russian; kolpak, strelets hat
papakha, papakha tall, papakha black, kubanka, fur cap, coonskin cap
mitre prussian, mitre british, mitre russian, mitre fusilier; mirliton + prussian, french, hungarian; feather bonnet
helmet cuirassier, cuirassier 1870, carabinier, dragoon, dragoon officer, dragoon elite, austrian, austrian officer, austrian 1850, tarleton, light dragoon, royal horse artillery, garde du corps, kurassier, chevalier guard, russian cuirassier, russian dragoon, british dragoon, household 1815, household, dragoon guards, bavarian, brazilian, colombian, mexican (all with "helmet " in front)
pickelhaube + officer, guard, landwehr, artillery, 1843, cover, bavarian, latin, brazilian
morion + black, gilt, etched, pikeman; cabasset, cabasset etched, kettle hat, pikeman pot (+ black, plumed), montauban, burgonet (+ black, etched), lobster pot (+ black), zischagge (+ black), sallet (+ visor, archer, black)
beret + british, para, commando, tank, sas, green, french, french commando, spetsnaz, un, olive, basque, boina, alpin; balmoral, tam o'shanter, blue bonnet
side cap, pilotka, garrison cap (+ airborne), field service cap, schiffchen, gorrillo, chapiri, calot, bustina, sajkaca, glengarry (+ plain)
coming: kepis, peaked caps, field caps, bush hats, knitted caps, scarves, sailor caps, ushanka, budenovka, steel helmets (m1 brodie adrian stahlhelm ssh-40 m33), pith helmets, czapka, landsknecht bonnet, montera, tank and pilot helmets

## Badges
`badge="eagle french"`, with a metal behind it: `"grenade silver"`. Names in `hats.BADGES`. `hats.badge(kind, width_cm)` returns the relief alone in centimetres facing +x (`.scale(CM)` for units).
