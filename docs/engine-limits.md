# Limits of the game engine

The map has 26,680 tiles. The largest size the game is made for (Huge) has 6,996. Two fixed limits in
`CivilizationVI.exe` are too low for that. The launcher raises them in the memory of the running game, right after the
program is unpacked and before anything is drawn. `launcher/engine/CivilizationVI.txt` lists every changed place.

Both limits only concern drawing. They play no part in the rules, so they cannot make two PCs disagree about the game.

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

## Safety

* The launcher compares every place with the table first. If a single one differs, for example after a game update, it
  changes nothing, closes the game and says so.
* The change happens only while the list is still empty, with the game's threads paused.
* Only DirectX 11 is supported. The DirectX 12 version is another program with its own addresses.

## After a game update

The addresses have to be found again: dump the program from memory while the old table no longer fits, search for the same
instructions, and write a new table. The comments in `CivilizationVI.txt` describe the format.
