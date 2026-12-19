-- Districts may be placed on strategic resources.
--
-- The check is part of the game's engine, which the launcher changes in memory (docs/engine-limits.md):
-- it lets a district on a resource that has both of these flags. They only count when a random map is
-- made, where they exclude each other, so no resource of the normal game has both.

UPDATE Resources SET NoRiver = 1, RequiresRiver = 1 WHERE ResourceClassType = 'RESOURCECLASS_STRATEGIC';
