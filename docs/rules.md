# Rules for the size of the map

Rules of the *Rules* mod made for a map this large. Each has a switch in the launcher and in the advanced game setup,
all are on, and each applies to every player, human or computer, at every difficulty.

* [Builders and engineers: three times the charges](#builders-and-engineers-three-times-the-charges)
* [Districts on strategic resources](#districts-on-strategic-resources)
* [Every military unit costs resources](#every-military-unit-costs-resources)
* [Triple amenities](#triple-amenities)
* [Siege units +1 range](#siege-units-1-range)
* [Units and territory +1 sight](#units-and-territory-1-sight)
* [Player colors](#player-colors)

## Builders and engineers: three times the charges

Every Builder has three times the charges it has in the normal game, after all bonuses: 9 instead of 3, 15 instead of 5.
All bonuses add up, so the mod triples the base and every bonus that applies to Builders:

| Source | Normal | With the mod |
|---|---|---|
| Builder | 3 | 9 |
| Pyramids, Qin Shi Huang, Guildmaster (governor) | +1 | +3 |
| Serfdom, Public Works | +2 | +6 |

Military Engineers get three times their charges too: 6 instead of 2, and bonuses to their charges (Hungary's, for one)
are tripled as well. Other units with charges (Archaeologists, Rock Bands ...) keep theirs. The texts of the game name the new amounts.

A leader who spends Builder charges on something else (Qin Shi Huang on wonders, Montezuma on districts) also has three
times as many to spend, and each one is worth as much as before.

## Districts on strategic resources

A district may be placed on a tile with Horses, Iron, Niter, Coal, Aluminum, Oil or Uranium, on land and on water. All
other rules of the district still apply. Once it is finished, the city gets the resource as if the usual improvement
stood there: the same amount per turn. The tile gives none of the yields of the resource or of the improvement, only
those of the district.

| Case | What happens |
|---|---|
| District under construction | Nothing yet, like an unfinished improvement. |
| Pillaged district | No resource until it is repaired. |
| Resource revealed after the district was built | The district supplies it from the moment the player can see it. |
| Player cannot see the resource yet | Nothing. The game does not say that there is something under the tile. |
| Oil in the sea | Needs Plastics as well as Refining, like an Offshore Oil Rig. |
| City centre on a resource | Unchanged, as in the normal game. |
| Bonus and luxury resources | Unchanged: a district removes what can be harvested and cannot go on luxuries. |

On land the technology of the improvement always comes before the one that reveals the resource, so nothing else is needed.

The rule holds for everyone, so the computer players may use it too.

Where a district may go is decided in the game's engine. The mod marks the strategic resources
(`mods/MegaEarthRules/Data/ResourceDistricts.sql`) and the launcher changes the check in memory
(`tools/engine/rules/resource_districts.s`, `sea_resources.s` and `resources_per_turn.s`, see [engine-limits.md](engine-limits.md)). **All players have
to start the game with the launcher.** The game's files stay as they are.

## Every military unit costs resources

So that armies cannot grow without limit, every military unit of every era needs a strategic resource. Units that needed
one already are unchanged. The others now cost **three quarters of a related unit of their era**, in the resource that
fits them:

| Unit | Resource | Measured against | Cost |
|---|---|---|---|
| Spearman, Archer, Catapult, Galley, Quadrireme, Warrior Monk | Iron | Swordsman | 75 % |
| Heavy Chariot, Chariot Archer (Egypt), Saka Horse Archer (Scythia) | Horses | Horseman | 75 % |
| Pikeman, Crossbowman, Skirmisher, Trebuchet, Nihang | Iron | Man-at-Arms | 75 % |
| Caravel | Iron | Musketman | 75 % |
| Pike and Shot | Niter | Musketman | 75 % |
| Privateer | Niter | Frigate | 75 % |
| Field Cannon, Ranger | Niter | Line Infantry | 75 % |
| AT Crew, Machine Gun, Spec Ops | Oil | Infantry | 75 % |
| Modern AT | Oil | Mechanized Infantry | 75 % |
| Aircraft Carrier | Oil | Destroyer | 75 % |
| Nuclear Submarine | Uranium | Submarine | 75 % |

A civilization's unique unit costs what the unit it replaces costs. A unique unit whose point was to need nothing while
the unit it replaces does (Rough Rider, Digger, U-Boat, Jong, Toa, Varu, Malon Raider, Mountie) costs a quarter instead.

With the *No upkeep* rule on, a unit's resource is paid once when it is built (30 times the normal amount per turn), so a
Machine Gun or AT Crew costs 23 Oil as the Infantry costs 30, a Crossbowman 15 Iron. With that rule off, the new costs are
paid like the old ones: an amount when built (at least 1) and an amount each turn.

Exceptions, all on purpose:

* **Support units** (Battering Ram, Siege Tower, Medic, Observation Balloon, Anti-Air Gun, Supply Convoy, Drone ...) keep
  the game's own costs: they need nothing.
* **Warrior, Slinger, Scout** and the uniques that replace them or come before any resource can be seen (Eagle Warrior,
  Gaesatae, Okihtcitaw, War-Cart, Sabum Kibittum): a civilization must be able to defend itself on the first turn.
* Barbarians, who have no stockpile.

The bonuses that change resource costs work on the new costs as they do on the old ones, because they are percentages of
the same numbers: Victor's *Black Marketeer* (80 % less in his city), *Retinues* and *Force Modernization* (half the
resources to upgrade), and the units that need no resources per turn (Lincoln's, José de Sucre's, the Hippodrome's). The production
list, the purchase list and the tech tree name the new cost, and a city without enough of the resource cannot build or
buy the unit, exactly as for the units that always needed one.

## Militia when out of resources

Part of the unit cost rule (switch *Militia when out of resources*, on by default, only with *Every military unit costs
resources*). A civilization at war that has run out of strategic resources used to throw 3-star Scouts at its enemy,
because the Scout was the only land combat unit it could still build. Now every civilization can raise a **militia**: a
melee unit that needs no strategic resource, one for each era that has a new melee infantry.

| Unit | Era | Civic | Strength | Production | Upkeep | Between |
|---|---|---|---|---|---|---|
| Levy | Classical | Military Training | 25 | 90 | 1 | Warrior 20, Swordsman 35 |
| Peasant Levy | Medieval | Feudalism | 38 | 160 | 2 | Swordsman 35, Man-at-Arms 45 |
| Town Militia | Renaissance | Humanism | 48 | 240 | 2 | Man-at-Arms 45, Musketman 55 |
| Volunteers | Industrial | Nationalism | 58 | 360 | 3 | Musketman 55, Line Infantry 65 |
| Home Guard | Modern | Mobilization | 68 | 430 | 3 | Line Infantry 65, Infantry 75 |
| Civil Defense | Information | Globalization | 78 | 650 | 4 | Infantry 75, Mechanized Infantry 85 |

* **Strength** is a third of the way from the melee infantry of the era before to this era's: a little stronger than the
  old one, much weaker than the new one. Civilization VI has no separate health per unit (every unit has 100 HP), so
  strength is what makes a militia weaker.
* **Unlocked in the civics tree** by a civic of the era, of about the same cost as the technology of that era's melee
  infantry. The civics tree shows the militia's icon under its civic. Civil Defense stays in the Information era, because
  it is stronger than the Infantry that is the best melee unit of the Atomic era.
* **Production** (and faith, where the game allows faith for melee units) is what that era's melee infantry costs.
  **Upkeep** is half its gold upkeep, rounded up. **It cannot be bought with gold**: its gold price is 1000 times the
  normal one.
* A militia upgrades only to the next militia, and like every unit can no longer be built once the next one can.
* No Ancient militia (the Warrior needs nothing already) and none for the Atomic and Future eras (no new melee infantry).
* Every civilization's own melee figures make up the militia, mixed with older weapons and loosely scattered: a
  rag-tag version of the era's infantry. Each era has its own icon: two crossed militia weapons in front of a helmet
  of the era.

**The AI.** The AI sees a militia as an ordinary melee unit, so it takes the better unit whenever it can pay the
resource, and the militia when it cannot. Scouts stay explorers. Tested on the full map from the Industrial era, 40
turns, 14 AI civilizations at war with a richer neighbour and their strategic resources taken away every turn:

| | Without militia | With militia |
|---|---|---|
| Scouts built by the AIs without resources | 39 | 0 |
| Militia built by the AIs without resources | | 20 (Town Militia and Volunteers) |
| Militia built by the AIs with resources | | 0 |

The AIs without resources still built Cuirassiers and Line Infantry with the few resources one turn brings in.

## Triple amenities

On a map this large a luxury has to serve far more cities, so:

* Each luxury resource gives its amenity to **12 cities** instead of 4 (Montezuma's 2 more cities become 6).
* An Entertainment Complex or Water Park gives **3** amenities instead of 1, and each of their buildings three times its
  amount: Arena 6, Zoo 3, Stadium 3, Ferris Wheel 6, Aquarium 3, Aquatics Center 3. The unique versions (Street Carnival,
  Hippodrome, Tlachtli, Thermal Bath) and the bonuses that add to these (Indonesia's on the coast, *Sports Media*, the Great
  People who add to entertainment buildings) are tripled in the same way.

## Siege units +1 range

Siege units shoot one tile further: Catapult, Trebuchet, Bombard, Artillery, Rocket Artillery and the Khmer Domrey.
Ranged units (Archer, Crossbowman, Field Cannon, Machine Gun and their uniques), ships and aircraft keep the game's own
range. Until 2026-12-22 ranged units and ships also had +1; that was too strong and was rolled back.

## Units and territory +1 sight

* Every unit sees one tile further.
* A player sees two tiles beyond the border of its territory instead of one. The game has no setting for that: it adds
  sight to the ring of tiles around a tile when that tile gets an owner. The launcher changes this in memory
  (`tools/engine/rules/territory_sight.s`) so that the second ring is added and removed in the same way, and the switch
  reaches the engine through a game script (`Scripts/TerritorySight.lua`) when the game loads. **All players have to start
  the game with the launcher.**

## Controls and music (Controls mod)

These change only what each player sees and hears, never the rules, so they have no switch.

* **Arrow keys:** the next or previous of your military units that wait for orders; **Shift + arrow keys:** all your
  military units, also those that sleep, are fortified, heal or have moved. The camera goes to the unit and a short note
  says which one (*Unit 3 of 12 ready: Line Infantry, 100 HP*). Right and Down go forward, Left and Up back. While the
  other players move you can look through your units this way; orders wait for your turn. The camera no longer moves
  with the arrow keys (use W, A, S, D), and W, A, S, D no longer open the screens they used to (Great Works and others).
* **Music** (pause menu, under Options): the theme of each civilization in the game's database, in the four versions the
  game has (Ancient, Medieval, Industrial and Atomic: the game plays these as the eras go by, there are no others).
  Tick themes or a whole civilization, then *Play my playlist*; *Play* on a line plays that theme at once, *Next* skips,
  *Repeat one* repeats the theme that plays, *Shuffle* plays the ticked ones in a random order, *Game music* gives the
  game its own music back. The playlist waits while a leader speaks to you and goes on after. Each player has their
  own; it is saved with the game (in the player's slot), so it is there again when the game is continued. The music
  volume in the game's own options applies.

## Player colors

Civilization VI gives each leader four color pairs. With 30 civilizations and many leaders sharing a main color, some
players had all four taken, and the game then drew their city banners and unit icons without any color: invisible
(Russia, Rome, Norway, the Ottomans, Spain, Sumer and the Zulu in a test). The *Map* mod gives every leader a fifth color
of its own instead of the last pair (`mods/MegaEarthMap/Colors/MegaEarthColors.xml`, made by `tools/build_colors.py`), chosen as far
as possible from all other colors. This applies to every game, with no switch.

## Tests

In a copy of a late-game test save, loaded without the multiplayer lobby, with both rules added to it:

* A Builder without bonuses made 9 improvements, a Builder bought with Serfdom made 15, then they were used up. A Military
  Engineer still had 2 charges.
* The game offered all seven land resources for five kinds of land districts, and oil in the sea for the Harbor. A
  finished district on each gave the city the same as the improvement before: Horses 2, Iron 2, Niter 2, Coal 3,
  Aluminum 2, Oil 3 on land, Oil 3 in the sea, Uranium 3.
* Under construction, pillaged, repaired, without the technology and resource added later: as in the table above.

In a hosted multiplayer game, one human and 29 AI players, with the rules as the lobby sets them (`test/scenarios/rules.json`
and `test/ingame`):

* 14 tiles with all seven resources, first with improvements, then with districts: the stockpile grew by the same
  amounts each turn (Horses 4, Iron 4, Niter 4, Coal 12, Aluminum 2, Oil 6, Uranium 3).
* Taking the resource from under each of the 14 districts did not change the yields of a single tile.
* The effects of Equestrian Orders, Drill Manuals and Resource Management gave +1 per district, as they do per improvement.
* A district taken away with *Removable districts* stops supplying at the next turn, and a new one can be placed there.
* Under construction, pillaged (by a script and by a Barbarian), repaired, and oil in the sea without Plastics, in the
  stockpile: as in the table above. This found a fault: the game filled the stockpile from districts that were not finished.
  `tools/engine/rules/resources_per_turn.s` corrects that.
* A resource under the city centre supplies the city, as in the normal game.

Not tested: a game with two real players.

### Unit costs, amenities, engineers, range, sight and colors

`python tools/check_balance.py` builds the game's database with and without each rule and checks every unit, building
and bonus (1234 checks): every military unit except the exceptions above costs a resource, units that had one keep it,
support units keep the game's own values, no unit needs a resource from a later era than itself, and the switches,
texts and launcher options match.

In a hosted multiplayer game, one human and 29 AI players starting in the Industrial era (`test/ingame`):

* Prices as the game shows them in the production list, the purchase list and the tech tree (the game's own tooltip):
  Machine Gun and AT Crew "Requires: 23 Oil", Crossbowman "Requires: 15 Iron", Infantry "Requires: 30 Oil" as before.
* With 50 Oil, buying a Machine Gun left 27, an AT Crew then 4; building a Machine Gun in the production queue also
  took 23. Without enough, the human and an AI player (Saladin) alike were refused with the game's own reason, "This
  unit requires 23 Oil", as for any unit that always needed a resource.
* Builders came with 9 charges, Military Engineers with 6. Archers, Crossbowmen and Artillery had range 3, Battleships 4.
* 5 luxuries (one of each) gave 60 amenities over 15 cities, 12 per luxury. An Entertainment Complex with an Arena gave
  a city 9 amenities; without the Arena 3.
* All 31 players (30 civilizations and the Free Cities) had a color of their own, Russia's banners and units red.
* 7 tiles given to a player far from its units: it saw the tiles 1 and 2 past the new border (6 + 12 + 18 tiles), and
  after giving them up nothing; every visibility count was back as before. With the switch off the second ring stayed
  dark (0 of 18). After saving and loading the game the second ring was still seen, and giving the land up cleared it.

Speed, in the same 4 late turns of the reference save as in [late-game-speed.md](late-game-speed.md) (turns 123 to 126,
30 civilizations): 180.4 s with this version, 183.8 s with the version before, 373.4 s without the faster AI turns; the
AI players made the same moves in all three.

Fewer units: two new games from the Industrial era, 30 civilizations, 25 turns played by the AI, one with the unit
costs and one without: 147 and 152 military units at the end, 132 s and 128 s for the 25 turns. At the start every
civilization has few units and enough resources, so the rule hardly matters yet; it limits armies once the stockpiles
run short, later in a game. The two games had different random seeds, so the small differences are within chance.
