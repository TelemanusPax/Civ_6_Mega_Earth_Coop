# Builder charges and districts on strategic resources

Two rules of the *Rules* mod. Each has a switch in the launcher and in the advanced game setup, and both are on.

## Builders: three times the charges

Every Builder has three times the charges it has in the normal game, after all bonuses: 9 instead of 3, 15 instead of 5.
All bonuses add up, so the mod triples the base and every bonus that applies to Builders:

| Source | Normal | With the mod |
|---|---|---|
| Builder | 3 | 9 |
| Pyramids, Qin Shi Huang, Guildmaster (governor) | +1 | +3 |
| Serfdom, Public Works | +2 | +6 |

Military Engineers and other units with charges keep theirs. The texts of the game name the new amounts.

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
