-- Units cost their strategic resource once, when built, instead of every turn.
-- Replaces "Remove Maintenance Costs" by thecheat789.

-- 30 for each unit of upkeep, but never more than a civilization can store: without that limit the
-- Giant Death Robot would cost 90 and could not be built.
UPDATE Units_XP2
SET ResourceCost = MIN(30 * ResourceMaintenanceAmount, IFNULL(
	(SELECT StockpileCap FROM Resource_Consumption WHERE ResourceType = Units_XP2.ResourceMaintenanceType), 50))
WHERE ResourceMaintenanceAmount > 0;

UPDATE Units_XP2 SET ResourceMaintenanceAmount = 0, ResourceMaintenanceType = NULL WHERE ResourceMaintenanceAmount > 0;
