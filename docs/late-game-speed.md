# Late-game speed

What makes late turns slow on this map, what the *Smooth Turns* mod does about it, and what was tried
and did not help. All numbers come from one PC (16 logical cores, 2560 x 1440) and a hosted multiplayer test
game: 26 AI civilizations, 18 city-states, the full map, fog of war off so that every unit is on screen,
Information era at turn 100 (test speed mod). Each comparison replays the same saved game, so the AI makes
the same moves in every run.

## Where the time goes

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

## What the Smooth Turns mod does

It locks *Quick Movement* and *Quick Combat* to on for every player for the whole game, whatever their options say. It uses
a *locked* value, as the game's own automated tests do, so nobody's own options change: in other games they are as before.
Every PC in a multiplayer game plays the AI turns and the game goes on when all have, so one player with animations on
would slow down everybody. With animations the AI turns take about twice as long (see above).

## What the launcher does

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

### Method

A copy of a test game at turn 122 (26 AI civilizations, hosted multiplayer, fog of war off) is loaded in a
fresh start of the game for each series. The time runs from the end of the human player's turn to the start of the next
one. At the start of each turn the test writes down every unit (kind, place, damage), every city and every player.

### Results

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

### What is left

About 47 seconds, of which 38 are computing on one thread:

* Path searches, 28 % of it: now mostly real work.
* Trade routes: each trader's city looks at the way to every city in the world once per turn, 2 seconds.
* Settling: each AI rates about 1,900 places per turn.
* About 7 seconds in which the display catches up. Combats hold it up for 0.3 to 0.8 seconds each.

Tried and left out: remembering amenities for the whole AI turn, not only during diplomacy. 100 of 280,000 answers would
have been wrong, so the AI could have decided otherwise.

## What did not help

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
