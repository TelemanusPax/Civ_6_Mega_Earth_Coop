# kit/sail.py: European-type sailing ships, 1450-1870

`from kit.sail import *` (brings `kit.core` too). Samples: `samples/fr_hermione.py` (frigate), `bb_shipofline.py` (three-decker), `pr_clipper.py` (topsail schooner), `ca_santamaria.py` (nao).

**Everything is in METRES**: bow +X, port side +Y, up +Z, waterline z = 0, amidships x = 0. The kit scales the ship to the game's model by itself.
A place on the hull is `(X, o)`: X along the ship, o = height **amidships**. The sheer is added by itself, so a wale, stripe or row of ports is one number all along.
A colour (`"#7a2a20"`) becomes painted timber; a whole material (`planks(...)`, `"brass"`) is used as it is.

## Quick way: vessel()
A complete, fitted and rigged ship of a usual kind. Change what differs, add your own things, return `s.figure()`.
```python
"""UNITED_STATES_FR: ..."""
from kit.sail import *
SHOW = dict(ground="sea", anim="Frigate_IdleA")

def build():
    s = vessel("Constitution", "frigate", L=53, B=13.3, D=6.0, title="Constitution", guns=15,
               paint=dict(side="#1b1b1c", wale="#1b1b1c", stripe="#ddd6c2", upper="#1b1b1c", trim="#ddd6c2", inside="#3c6b57", bottom=copper()),
               flag=dict(ensign="usa15", jack="usa13", top="usa15"), figure=billet(1.4),
               stern=dict(windows=[(3.7, 1.1, 6, .64)]), rig=dict(H=57, yards=4, stays=dict(jibs=("foretop", "jib"), between=("maintop",))))
    s.add(barrel().move(*s.floor(-3, s.decks[0][2], 2.5)), "fittings")
    return s.figure()
```
| kind | what | game model | L, B, D |
|---|---|---|---|
| caravel | 2 lateen masts, 1450-1550 (`rig=dict(kind="nao")` = square rig) | Caravel | 20, 6.4, 2.2 |
| galleon | long beak, high stern, open gallery, 1550-1650 | Frigate | 34, 9.8, 4 |
| dutch | small warship or trader 1640-1720, carved high tafferel, lateen mizzen | Frigate | 33, 8.6, 3.4 |
| frigate | 1740-1820 | Frigate | 44.2, 11.2, 4.9 |
| liner2, liner3, liner4 | ship of the line with 2-4 gun decks, black and ochre | Frigate | 53-61 |
| steamer | big frigate 1830-1865, flush deck, white or ochre stripe, davits (engine parts are yours) | Frigate | 54, 13.6, 5.8 |
| sloop | corvette, brig or merchantman, one open deck, 1770-1850 | PrivateerA | 32, 8.8, 3.8 |
| schooner | topsail schooner 1800-1850 | PrivateerA | 27.4, 7, 2.9 |
| cutter | one mast with a huge mainsail | PrivateerA | 18.6, 6, 2.3 |
| xebec | 3 lateen masts, long prow and stern platform | PrivateerA | 30, 7.4, 2.5 |

`vessel(name, kind, model, L, B, D, high=1, paint={}, stripes=[(o0, o1, colour or motif())], guns=ports a side or [per row], figure=Part | "none", flag=name | {"ensign", "jack", "top", "main", "fore", "mizzen"}, title, cloth=canvas(...), crew=True | False | {coat=, kind=}, **steps)`
- paint keys: bottom wale side stripe upper trim inside lid lidin stern frame cap wall mast yard.
- steps (dict = changes the kind's own options, `None` = leave out): lines hull rows decks walls stern gallery head bowsprit cathead rig fit deckguns men lanterns nets pins davits balcony rail ribs. The numbers of each kind are in `TYPES`, all in metres of the size in the table.

## By hand (all samples do this)
```python
s = Ship("Name", "Frigate", L=44, B=11, D=4.9, long=66)       # hull length, beam, draught; long: bowsprit end to boom end
s.lines(...); s.hull(...); s.band(...); s.deck(...); s.wall(...); s.stern(...); s.gallery(...); s.head(...); s.bowsprit(...); s.cathead(...)
s.rig("ship", 48); s.guns(...); s.add([...], "fittings"); s.crew([...]); s.flag(...); return s.figure()
```
### Hull
- `s.lines(sheer=(bow, stern), x0, flat, breadth, full, tumble, bow, stem, stern, post, top, drag, sid, wale)`: shape curves are lists `[(o, value), ..]`. `full` 0 sharp .. 1 boxy; `top=[(-99, 6.2), (-9, 5.0), (12, 5.6)]` steps of the rail from stern to bow; `stem` metres forward of the stem at each height; `post` the stern profile (negative = aft).
- `s.hull(paint=[(colour, up to o)..], ports=[ports(...)], bottom, thick, inside, cap, marks)`; `ports(o, [X..], w, h, lid, lidin, swing, gun=gun(...), reach, deep, dark, line, frame)`; `spread(a, b, n)` = n even places.
- `s.band(o0, o1, t, colour, x=(X0, X1))` wale, moulding, frieze; `s.rib(X, o0, o1)` skids; `s.ladder(X, o0, o1)`; `s.arcade(X0, X1, o, h)` little arches (1450-1650); `s.pavises(X0, X1, [colours])` shields on the rail; `s.stanchions(X0, X1)`; `s.hammocks(X0, X1)`; `s.pinrail(X0, X1)`; `s.balcony(o)` open stern gallery (1550-1700).
- `s.deck(o, X0, X1, hole=(X0, X1, half width))`; `s.wall(X, o0, o1, face=1, doors, windows)`; `s.floor(X, o, y, up)` = point on a deck; `s.deckz(X)` = height of the highest deck there.
- `s.stern(paint, windows=[(o, height, number, width)], taff, crown, arch, bulge, ledges, trim, light, deck)`; `s.gallery(length, out, floor, ceil, low, roof, windows)`; `s.on_stern(part, t, o)`, `s.on_side(part, X, o)` lay flat ornaments on: `scrollwork(w, h, n) shield(w, h, colour, charge, pic) writing("NAME", h) volute(...)`.
- `s.head(reach, nose, root, top, rails, timbers, mt, trim, board, figure)`. Figureheads: `statue(h, dress, male, crown, gilt) lion(h) eagle(h) putto(h) billet(h)` or any Part (Sculpt) that looks to +X with its base at the origin.
- `s.cathead(X, o, out, anchor_=anchor(4.2))`; `s.bowsprit(z, out, steeve, d, jib, fly, striker, sprit, bob, net)`.
- Free points: `s.H(X, o, out)` on the port side, `s.top(X)` rail height, `s.oz(X, z)` the o of a height above the water, `s.side(X, o)` 4x4 frame, `s.T(t, o)` on the stern, `both(part)` = part and mirror image.

### Rig
`s.rig(kind, H, sails, yards, cloth, masts={name: options}, aft, spanker, stays, channel, mt, yard_mt)`
- kind: ship bark brig brigantine schooner topsail cutter ketch nao galleon caravel xebec. H: main truck above the water in metres.
- sails: `"full" "easy" "topsails" "none"` or `{mast: ("set", "furled")}` with yard numbers, such as `{"main": ("12", "0")}`. yards: 3, or 4 with royals. aft: `"gaff"`, `"lateen"` (before 1750) or None.
- `stays=dict(jibs=("foretop", "jib"), between=("maintop",))`: names of the stays that carry a sail (fore foretop jib foregallant main maintop maingallant mizzen mizzentop).
- Mast by mast (their options also go into `masts`): `s.crossed(name, x, H, n, set_, furled, widths, wide, parts, brace, sail, each, shroud)` square; `s.gaffed(name, x, H, n, boom, gaff, peak, topsail="gafftop")`; `s.latin(name, x, H, L, z, angle, f, tack, clew)`; then `s.allstays()`, `s.running()`.
- Single pieces: `s.mast s.yard s.square s.staysail s.gaff s.gafftop s.lateen s.studding s.shrouds s.stay s.channel furl()`.
- Sail options (`sail=dict(...)`, one yard: `each={1: dict(...)}`): `reefs=(.88, .77) points bunt belly cut="up"|"leech" mt=canvas("#7a3a22")`, `decal=material` (picture over the sail), `emblem=[("plain #8e1f1c rough=.9 bumpy=0", cross(5), (.5, .5))]` (or any list of four-cornered pieces in metres).

### Loose pieces (on z = 0; add with `s.add(list, "fittings")`)
`hatch(l, w, cover="grating|boards|tarp") grating wheel(r, double) binnacle capstan(bars=8) windlass bitts belfry skylight companion stairs(h, run) boat(L, B, D) davits(w) barrel coil lantern(h) tiller balustrade(points) baluster(h) platform(kind)`
Guns: `gun(cal, length)`, `carriage(g)`, `s.guns([X..], o, cal=.09)` pairs on an open deck, `lombard(L)` 1450-1550, `swivel(L)`. People: `s.crew([(X, y, o, turn, dict(kind="officer", coat="#22304e"))])`, kind sailor officer marine cap; `man(...)` for one.
Flags: `s.flag(name, at, h, to=direction, bones="auto", sway=sail bone, staff=length)`; names in `FLAGS`. Your own: `s.flag((ratio, art("myname", ratio, [("fill", "#..."), ("cross", "#...", .2)])), at, h)`; the drawing steps are listed at `art()`. `art` draws once: delete `art/sail_<name>.png` after a change.
Materials: `planks(c, w, seam, streak, pegs, gloss) timber(c) canvas(c, stain, glow) copper() pole(c) pane() motif(c, c2, c3, kind="diamond|chevron|stripe|check|wave|zigzag", w, h)`; constants `PINE DECK CLOTH TAR HEMP IRON GILT BLACK DARK`. All are made for ship size: no `scale=` needed.

## Skeletons
| model (length) | hull | square sails | other bones |
|---|---|---|---|
| Frigate (63) | Body | fore Sail9A/B, 8, 7; main 6, 5, 4; mizzen 3, 2, 1 (lowest sail first) | jibs SailFrontA-C, spanker or lateen SailRearB/A, guns CannonLeftA-G, CannonRightA-G |
| PrivateerA (47.5) | Base | fore SailMainLowA/B, MidA/B, TopA/B; main LowC/D, MidC/D, TopC/D | jibs SailFrontB, A; foresail and staysails SailMidA-G; spanker SailRearC/B, gaff topsail SailRearA; CannonLeft/RightA-F; FlagBase, FlagA, FlagB |
| Caravel (53) | Body | fore SailFrontUp../Down..; main SailMainUp.., topsail SailTopDown.. | lateen SailRearBase, second lateen SailRearUpRight; FlagA-D |
| IroncladA (31) | Body | none: sails are fixed to the hull | CannonLeft/RightA-C |

The kit binds all this by the key of the sail (`fore0 main1 jib0 spanker lateen gafftop`), moves the bones into the sails and lets the guns **in ports** recoil on the nearest cannon bone; `bones="auto"` puts a flag on the flag bones.
Animations (idle, run, stop, attack, death): `Frigate_IdleA RunA RunStopA AttackL AttackR DeathA`; `Privateer_IdleA RunA RunStopA Attack_L Attack_R Death`; `Caravel_IdleA RunA RunStopA Attack_Cannons_L Attack_Cannons_R Death`; `Ironclad_IdleA RunA RunStopA AttackL AttackR Death` (each with the first word in front).

Masts for an ironclad of another module: make a `Ship` with the same L, B, D, call `lines`, `rig` and give its parts to your figure with `s.figure(fig=f, mid=0)` (untested with real ironclads).

## Tips
- Look at the hull first (`rig=None`), then the rig: `--views hero,left,rear --size 800x760`; details with `--target 22,0,6 --zoom 5` (model units).
- Beam = L / 3.8 (warship), L / 3 (nao), L / 4.2 (clipper); main truck above water = about 1.7 x (L + B) / 2 for a ship rig.
- Triangles: frigate 105 000, schooner 60 000, three-decker 120 000. To save: `sail=dict(points=1.6)`, `shroud=dict(gap=.8)`, `crew=False`, `nets=()`.
- For another people keep the kind and change paint, stripes with `motif()`, figurehead, flag, crew coats and sail cloth or emblem.
