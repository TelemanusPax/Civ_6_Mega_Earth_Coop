# Limits of the game engine

The map has 26,680 tiles. The largest size the game is made for (Huge) has 6,996. Two fixed limits in
`CivilizationVI.exe` are too low for that. The launcher raises them in the memory of the running game, right after the
program is unpacked and before anything is drawn. `launcher/engine/CivilizationVI.txt` lists every changed place.

Both limits only concern drawing. They play no part in the rules, so they cannot make two PCs disagree about the game.

While the game runs, the launcher changes two more sets of places, see
[Changes while the game runs](#4-changes-while-the-game-runs).

## 1. Terrain heights: the endless loading screen

The terrain is stored in blocks, and the function that looks up the height at a position finds the block by a number
with 12 bits: at most 4,096 blocks. This map needs about 5,400. Blocks beyond the limit got the number of an earlier
block, with the marker for "this is a reference" set by the overflowing 13th bit. A loop that follows references until it
finds a real block then never ended, and the game froze on the loading screen for good.

The change gives the number 13 bits (8,192 blocks): eight constants, the mask `FFF` becomes `1FFF`, and the marker bit
that would overlap is not used any more.

## 2. The renderer's list of resources: missing graphics and crashes

The renderer keeps a list of textures, buffers and similar resources with room for 32,768 entries. This map needs about
38,600. Everything after the limit was not drawn, or crashed the game later.

The list consists of three arrays inside the program's fixed memory (4, 40 and 72 bytes per entry) with other data
right behind them, so they cannot grow in place. The launcher allocates new memory near the program for 65,536 entries and
changes every reference, the two checks of the limit, and the code that clears the arrays. One function is also used for
another list, so it gets its own changed copy.

## 3. Figures per unit: a limit that stays

A unit can show at most 16 figures. The game makes room for 16 and then writes every figure the unit has, so a 17th one
overwrites whatever lies behind that memory and the game crashes later, often somewhere else entirely. This limit is
not raised. Instead the unit mod never goes over it (`launcher/UnitArt.cs` refuses a table with more than 16).

The game merges the figures of a unit by entry name. An entry with a new name is added to the game's figures instead of
replacing them, which once turned Line Infantry's 13 figures into 4 + 13 = 17 and crashed the game at the first Line
Infantry. So the unit art keeps the game's entry names and marks each figure list as a replacement.

## 4. Changes while the game runs

The computer players' turns, the rule for districts on strategic resources and the sight of territory need changes in the code of the
running game (`launcher/RunningPatch.cs`). The game's files stay as they are.

| Table | Program | What it is for |
|---|---|---|
| `launcher/engine/GameCore.txt` | the rules, `GameCore_XP2_FinalRelease.dll`, loaded again for every match | less computing per turn, districts on strategic resources, sight of territory |
| `launcher/engine/Display.txt` | `CivilizationVI.exe` | showing the computer players' moves faster |

The sources are in `tools/engine/rules` and `tools/engine/display`, each with a comment that explains it.
`python tools/build_engine_patches.py` turns them into the two tables. How much time they save is in
[late-game-speed.md](late-game-speed.md).

Some of the code keeps notes: in 1 MB of memory that the launcher adds to the game, and per thread in bytes that Windows
leaves to programs (`TEB.UserReserved`). The notes are only valid within one search, one AI's diplomacy or one turn start,
and are numbered so that old ones are never used.

The free room inside the rules program is used up, so larger code goes into that memory as well ("far" code, a `data`
line in the table): the place in the program jumps there through an address the launcher keeps in the free room.
`tools/engine/rules/territory_sight.s` (the second ring of sight around territory) works this way. Its layout:

| Offset | What |
|---|---|
| +0x00 to +0x10 | numbers of the current search, diplomacy, trade round, and the rules thread |
| +0x18 | where the rules program is loaded, written by the launcher for every match |
| +0x28 | the territory sight switch, off at the start of every match, set by `Scripts/TerritorySight.lua` |
| +0x1000 to +0xBFFFF | notes of the AI changes |
| +0xC0000 | far code |

The memory may hold code (the launcher asks Windows for memory it may run). In the tables, 8 bytes that end in five
`5A` stand for an address in it: the first three bytes are the offset.

The district and sight rules are part of the rules: every PC in the game needs them, or the PCs disagree about what is allowed. All
players therefore have to start the game with the launcher, and with the same version of it.

## Safety

* The launcher compares every place with the table first. If a single one differs, for example after a game update, it
  changes nothing, closes the game and says so.
* The change happens only while the list is still empty, with the game's threads paused.
* Only DirectX 11 is supported. The DirectX 12 version is another program with its own addresses.

## After a game update

The addresses have to be found again: dump the program from memory while the old table no longer fits, search for the same
instructions, and write a new table. The comments in `CivilizationVI.txt` describe the format. The addresses in
`tools/engine` have to be found again too, then run `python tools/build_engine_patches.py`.
