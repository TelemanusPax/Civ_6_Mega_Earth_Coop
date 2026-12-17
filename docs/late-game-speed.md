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

While the computer players take their turns, it switches on quick movement and quick combat on that PC.
When the player's own turn begins, their own settings are back, so their units and the other player's units
move as they chose.

It uses a *locked* value, as the game's own automated tests do. Setting the value itself would not do: the
game copies it into the player's options within about ten seconds, and the player's choice would be lost.
A locked value stays out of the options, and unlocking it brings back exactly what the player had chosen.

Every PC in a multiplayer game plays the AI turns, and the game goes on when both have, so the mod helps
whoever has animations on.

Tested from the turn-100 save with quick movement and quick combat switched off in the options, so with all
animations: with the mod the AI turns took 30.6 and 42.1 seconds, against 30.9 and 36.8 with both switched on
in the options. Without the mod, animations make the AI turns about twice as long (see above). The player's
own settings were back for their turn.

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
