# Late-game speed

What makes late turns slow on this map, what the *Smooth Turns* mod does about it, and what was tried
and did not help. All numbers of the first two rounds come from one PC (16 logical cores, 2560 x 1440) and a hosted multiplayer test
game: 26 AI civilizations, 18 city-states, the full map, fog of war off so that every unit is on screen,
Information era at turn 100 (test speed mod). Each comparison replays the same saved game, so the AI makes
the same moves in every run.

## Third round: another half off

The first two rounds are described further down; they were in the version players had until December 2026. *Before* in this section is that
version (commit `b0628e5`), *after* the one with the changes below.

### Results

| Test | Turns | Before | After | |
|---|---|---|---|---|
| **Late game**: first map, turn 122, 26 civilizations, 987 units | 4 | 172.1 s | 83.5 s | **-51.5 %** |
| **Many units**: the same three turns later with 20 more units for each civilization and 5 for each city-state, 1,460 units | 3 | 140.7 s | 69.7 s | **-50.4 %** |
| **The new map**: turn 365, 34 civilizations, 28 city-states, about 850 units after more were added | 3 | 78.2 s | 42.4 s | **-45.8 %** |

Turn by turn, in seconds:

| Test | Before | After |
|---|---|---|
| Late game, turns 123 to 126 | 41.7, 41.5, 44.8, 44.1 | 19.8, 19.7, 21.3, 22.7 |
| Many units, turns 127 to 129 | 46.0, 46.4, 48.4 | 22.4, 23.2, 24.1 |
| New map, turns 366 to 368 | 24.9, 27.2, 26.0 | 14.2, 13.9, 14.3 |

Two longer series, which were run for the comparison of the AI further down: turns 61 to 85 took 474.8 s before and 245.1 s after (-48.4 %), turns 101 to 112
340.1 s and 155.3 s (-54.3 %).

**Half is reached in the late game of the first map, with and without extra units, but not on the new map (-45.8 %) and not in the middle of the game (-48.4 %).** Turns there are
shorter to begin with, so the part that nothing can be done about weighs more. "Before" on the new map is the old program with the new map and civilizations.

### Method

The same as in the round before: a fresh start of the game for each series, a copy of a saved game, a hosted multiplayer game with the fog off.
The time runs from the end of the human's turn to the start of the next one. Before and after were run one after the other,
with nothing else running, and a sampling profiler ran along in all of them. The scripts replay the save and end the turn as a person would; they decide what the game insists on and
nothing else.

### What was slow, and what changed

A profile of the rules thread and of the display (a sample of both every few milliseconds) showed three kinds of waste.

| Source | What it saves |
|---|---|
| `rules/more_passes.s` | The program sent the rules one message per step, and waited for the display after each: 50 to 60 pauses of 0.05 to 0.3 seconds per turn. One message is now good for up to eight steps while no human's turn is on. How many depends only on the state of the game, so all PCs do the same ones. |
| `rules/city_news.s` | After each change the rules made complete copies of the player and all of its cities for the display, about 20 % of the computing. Now AI players are copied every 17 seconds or so and when a human's turn starts. |
| `rules/path_steps.s` | Path searches looked at steps back to tiles already reached at no higher cost, and walked over the whole map (3 MB) before each search. |
| `rules/round_yields.s`, `rules/peace.s` | While the AI rates places for cities, the yields of a tile and who keeps out of whose loyalty are found out once, not up to 91 times. |
| `rules/diplomacy.s` | The list of what could be in a deal asked for a player's income for every single thing. |
| `rules/repeated_moves.s` | A unit that has made its move no longer gets further orders to walk to villages it cannot reach this turn. **The one change the AI's game can tell**, see below. |
| `display/catch_up.s` | The display handles everything that is waiting in one frame, does not draw the world in those frames, and units on the move do not wait a frame for each step. |
| `display/unit_removed.s` | Saves nothing, but the line above needs it, see "A turn that never ended". |
| `launcher/RulesThread.cs` | Windows put all busy threads of the game on one half of the processor, two on a core. The two that count now have a core each, next to each other, and the rest of the game the others: 14 % on a processor with 2 x 4 cores. |

### How we know that the AI plays as well as before

* On the new map every unit (kind, place, damage), city and population was **identical** in both versions at the start of all four turns.
* On the first map they are identical too when the change of the village orders is left out. This was checked after each step.
* With it, some units stand elsewhere: in the late game 1, 3, 52 and 149 of about 1,000 at the start of turns 123 to 126, with many units 2, 3 and 6 of about
  1,460. From turn 60 on, both versions played 25 turns with **one** unit different at the end.

Small differences grow, as any change does in this game. So the question is whether the AI does worse. From turn 100 both versions played 12 turns, four times each: once as saved, and
three times with two or three units of AI players moved by one tile first, the same ones for both versions. The sum of all 26 civilizations at turn 112:

| | Before (4 games) | After (4 games) | Mean |
|---|---|---|---|
| Score | 15,795 to 15,905 | 15,771 to 15,906 | 0.0 % |
| Cities | 202 to 206 | 203 to 207 | +0.5 % |
| Population | 2,110 to 2,125 | 2,113 to 2,132 | +0.3 % |
| Districts | 1,137 to 1,159 | 1,138 to 1,161 | +0.2 % |
| Technologies | 1,231 to 1,234 | 1,231 to 1,232 | -0.1 % |
| Civics | 852 to 856 | 854 to 855 | +0.1 % |
| Military strength | 18,920 to 20,684 | 19,162 to 19,989 | +0.2 % |
| Units | 750 to 768 | 759 to 764 | +0.5 % |
| Science per turn | 4,576 to 4,734 | 4,520 to 4,766 | -0.4 % |
| Culture per turn | 3,966 to 4,059 | 3,973 to 4,082 | -0.5 % |
| Gold in the bank | 38,419 to 40,303 | 37,382 to 39,982 | -1.6 % |
| Villages found | 7, 10, 7, 8 | 7, 10, 7, 8 | the same |

The two versions are level. Moving three units by one tile changes a game more (662 units and 48 cities different after 12 turns) than the new version does (517 and 30).
One thing points the same way in all four pairs: the AI has 0.8 to 2.7 % less gold in the bank, and a few more units.

Limits of this: four games of 12 turns on one save, one of the four changes had next to no effect, and a difference below about 1 % could not be told from chance.

### The interface shows the right numbers

After each turn the test compares gold, science, culture, faith and the yields of all cities as the interface shows them with what the rules say, for every
player. All are the same in both versions.

It was not so at first. A player's income also changes when *other* players start their turns, and the game sends no news of it. The old version
showed the right number only because its display was seconds behind and looked later. With the faster display some incomes of AI players were up to 4 % off. Now
everybody is copied once more when a human's turn starts (`city_news.s`).

### A turn that never ended

In the long comparison the new version stood still at turn 60 of one save, each of three times. The end of the turn waits until every unit on the move has reported
its arrival, and seven units had been taken off the map while still on their way. That is a mistake in the game itself: to remove a unit it puts the last unit of
its list in the removed one's place first and then lets go of the walks at the end of the list, which are none by then. In the original game a unit has always arrived before it is removed, so
nobody sees it. With the faster display it can still be walking. `display/unit_removed.s` lets go of the walks first, and the turn ends.

Another cure, to let such units arrive first, worked too but cost a third of the gain (late game -42 %, many units -38 %).

### What is left

About 20 seconds on the first map and 13 on the new one. Most of it is real work on one thread: path searches, trade routes and places for cities. The rest is fights that the display
shows one after the other.

## The first two rounds

### Where the time goes

At turn 100 the AI players need **31 to 36 seconds** per turn with quick movement and quick combat on.
With both off, the AI turns took **76 to 87 seconds** at turns 66 to 74, twice as long as with them on.

| Part of a 33-second AI turn | Seconds |
|---|---|
| AI decisions (the game's own profiler, `Game_01_GameCoreProfile.csv`) | about 21 |
| The game core waiting for the screen (it takes one step per drawn frame) | about 10 |
| End of turn | about 3 |

* The 26 AI civilizations take about 80 % of it, the 18 city-states 12 to 18 %, barbarians and free cities 2 %.
* Single AI players spike. England once needed 8.5 seconds alone: a new military engineer tried 81 railroad
  goals that it could not reach, and each failed path search covers a large part of the map. Japan's
  archaeologist fails about 20 path searches every turn. This is in the game's own AI code, which mods cannot
  change.
* Saving the game at turn 100 stops it for about 3 seconds (8 MB file). Autosaving every few turns is a good balance.
* The game uses up to 12.5 GB of memory by turn 110.

### What the Smooth Turns mod does

It locks *Quick Movement* and *Quick Combat* to on for every player for the whole game, whatever their options say. It uses
a *locked* value, as the game's own automated tests do, so nobody's own options change: in other games they are as before.
Every PC in a multiplayer game plays the AI turns and the game goes on when all have, so one player with animations on
would slow down everybody. With animations the AI turns take about twice as long (see above).

### What the launcher does

The rest of the wait is in the game's engine, where a mod cannot reach. The launcher changes the engine in memory
(`tools/engine`, see [engine-limits.md](engine-limits.md)). None of the changes touches what the AI decides.

A profile of the turns from 120 on showed about 55 seconds of computing in a wait of 67 seconds, then 11 to 14 seconds in
which the display catches up.

| Source | What it saves |
|---|---|
| `rules/city_tile.s` | Looks at one tile instead of all 26,680 when yields change. It was about 15 % of the computing. |
| `rules/repeated_moves.s` | Leaves out a move order that the next order for the same unit replaces, if the unit has too little movement left for any step. |
| `rules/path_back.s`, `rules/path_tiles.s` | Path searches work out the same things once instead of six times. |
| `rules/path_list.s` | Looks for a tile's place in the sorted list from the last place, not from the ends. |
| `rules/diplomacy.s` | While one AI weighs deals and wars, remembers yields, amenities and loyalty of the cities it has asked about. 9 of 10 questions were repeated. |
| `rules/settling.s` | Stops looking for the tiles of a landmass when all are found. |
| `rules/trade_routes.s` | Searches the trade routes of a city once at the start of a turn, not once per trader in it. |
| `display/run_ahead.s`, `display/catch_up.s`, `display/world_back.s` | Show many events per frame while there is a backlog, and draw the world less often until it is gone. The interface keeps going. |
| `launcher/RulesThread.cs` | Asks Windows to keep the one thread that works out the turns on one processor core. Only on PCs with 6 cores or more. |

#### Method

A copy of a test game at turn 122 (26 AI civilizations, hosted multiplayer, fog of war off) is loaded in a
fresh start of the game for each series. The time runs from the end of the human player's turn to the start of the next
one. At the start of each turn the test writes down every unit (kind, place, damage), every city and every player.

#### Results

| Turn | Moves / combats | Before | After | |
|---|---|---|---|---|
| 123 | 1861 / 36 | 92.1 s | 44.0 s | -52 % |
| 124 | 1807 / 34 | 81.9 s | 43.9 s | -46 % |
| 125 | 2022 / 38 | 96.0 s | 48.3 s | -50 % |
| 126 | 2053 / 30 | 103.4 s | 47.6 s | -54 % |
| Sum | | 373.4 s | 183.8 s | **-51 %** |

*Before* already has quick movement and quick combat on. Every unit, city and player was the same in both series at the
start of turns 123 to 126, so the AI played the same game. *Before* was measured
twice, hours apart: 373.4 s and 372.2 s.

The steps on the way, sums of the same four turns, each from its own start of the game:

| With | Sum | |
|---|---|---|
| city_tile, repeated_moves, path_back and the display | 288.1 s | -23 % |
| and path_tiles, path_list | 243.7 s | -35 % |
| and the yields of diplomacy | 217.0 s | -42 % |
| and its amenities and loyalty | 196.8 s | -47 % |
| and settling | 192.3 s | -49 % |
| and trade_routes | 189.1 s | -49 % |
| and the thread on one core | 181.2 s | -51 % |
| the final version, measured again | 183.8 s | -51 % |

Two runs of the same version differed by up to 1.5 %. The core matters most on processors whose cores are in groups with a cache
each, like the one of the test PC (2 x 4 cores); on others it may save less. The rest does not depend on the processor.
In a multiplayer game the turn ends when the slowest PC is done.

The answers that `diplomacy.s` remembers were checked for a whole turn: each was worked out again and compared, and not one of
1.1 million was different.

#### What is left

About 47 seconds, of which 38 are computing on one thread:

* Path searches, 28 % of it: now mostly real work.
* Trade routes: each trader's city looks at the way to every city in the world once per turn, 2 seconds.
* Settling: each AI rates about 1,900 places per turn.
* About 7 seconds in which the display catches up. Combats hold it up for 0.3 to 0.8 seconds each.

Tried and left out: remembering amenities for the whole AI turn, not only during diplomacy. 100 of 280,000 answers would
have been wrong, so the AI could have decided otherwise.

### What did not help

Same save, the same 5 turns from turn 100:

| Change | AI turn, mean |
|---|---|
| Nothing changed | 32.7 s |
| AI logging off | 33.9 s |
| AI looks for targets only within 30 tiles | 35.2 s |
| The game's own formation sizes instead of up to 16 figures | 34.6 s |

* **Minimised window:** no change; the game keeps drawing about 55 frames per second.
* **Strategic View during the AI turns:** slower, 56 seconds instead of 33 to 35 in one test. Stay in the 3D view.
* **Camera over the ocean:** at most 10 % faster.
* **Frames 10 ms longer** (an experiment): AI turns 15 to 20 % longer. A slower graphics card makes AI turns longer.
* **Game core threads:** the game uses 5 of the 16 and most AI work runs on one thread, so more would not help.
* **Higher priority for that thread:** no difference.
