# Making a civilization unique

Every civilization of this mod is plain for now. What makes one special goes here, and only here:
`tools/build_civs.py` rewrites the other files of the mod, but never this folder.

1. Write `Data/<Civ>.sql` (game rules) and `Text/<Civ>.sql` (names and descriptions, `LocalizedText`).
2. Run `python tools/build_civs.py`. It lists the new files in the mod. They load after the plain civilizations.
3. Run `python tools/check_civs.py`. It builds the game's database with the mod and reports broken links. It also counts
   the abilities (0 while every civilization is plain).

Names: `CIVILIZATION_ME_<KEY>` and `LEADER_ME_<KEY>`, with the keys from `tools/civs/roster.py`.

An ability of a civilization, as an example:

```sql
INSERT INTO Types (Type, Kind) VALUES ('TRAIT_CIVILIZATION_ME_MAORI_VOYAGERS', 'KIND_TRAIT');
INSERT INTO Traits (TraitType, Name, Description) VALUES
	('TRAIT_CIVILIZATION_ME_MAORI_VOYAGERS', 'LOC_TRAIT_ME_MAORI_VOYAGERS_NAME', 'LOC_TRAIT_ME_MAORI_VOYAGERS_DESCRIPTION');
INSERT INTO CivilizationTraits (CivilizationType, TraitType) VALUES
	('CIVILIZATION_ME_MAORI', 'TRAIT_CIVILIZATION_ME_MAORI_VOYAGERS');
-- then TraitModifiers, Modifiers and ModifierArguments, as in the game's own Civilizations.xml
```

A unique unit or building also needs `UnitReplaces` / `BuildingReplaces`, an icon and a 3D model; the simplest is to
reuse one of the game's models. The start screen shows abilities from its own list (`PlayerItems`, `Players` in
`Config/Config.sql`), so an ability has to be added there too.
