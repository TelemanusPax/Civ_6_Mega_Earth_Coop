-- Every unit sees one tile further. (One tile more around your own territory is done by the launcher,
-- see docs/rules.md.)
UPDATE Units SET BaseSightRange = BaseSightRange + 1;
