-- Every unit moves one tile further. Replaces "More Movement" by p0kiehl.
-- Traders and spies do not move by movement points.
UPDATE Units SET BaseMoves = BaseMoves + 1 WHERE UnitType NOT IN ('UNIT_TRADER', 'UNIT_SPY');
