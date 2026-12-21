-- Every military unit costs a strategic resource, against unit spam. Players, AI and city-states alike.
--
-- A unit that cost nothing costs 3/4 of what a unit of its time that needs a resource costs (its
-- counterpart): AT Crew and Machine Gun 3/4 of the Infantry's oil. The counterpart's cost is read after
-- the other rules, so with "No strategic resource upkeep" on Infantry costs 30 oil and these 23.
-- A unique unit that replaces such a unit costs the same. A unique unit that is free while the unit it
-- replaces needs a resource, or a free unique unit that replaces nothing, costs 1/4.
-- Units that already cost a resource keep their cost. Policies and bonuses that lower resource costs
-- (Professional Army, the Black Marketeer) work on these as on all others.
--
-- Not changed: units available from the first turn, before any strategic resource can be seen
-- (Warrior, Slinger, Scout and the unique units that replace them), support units (Battering Ram,
-- Siege Tower, Military Engineer, Medic, Observation Balloon, Drone, Supply Convoy, Anti-Air Gun,
-- Mobile SAM) and the Barbarians' own units. See docs/rules.md.
--
-- A rounded quarter or three quarters is at least 1. With the upkeep rule off, units of the
-- industrial eras pay 1 per turn as their counterpart does: there is nothing smaller than 1.

CREATE TABLE MegaEarthUnitCosts (UnitType TEXT PRIMARY KEY, ResourceType TEXT NOT NULL, Counterpart TEXT NOT NULL, Share REAL NOT NULL);

INSERT INTO MegaEarthUnitCosts (UnitType, ResourceType, Counterpart, Share) VALUES
-- Ancient and Classical: 3/4 of a Swordsman or Horseman
('UNIT_SPEARMAN',           'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
('UNIT_ARCHER',             'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
('UNIT_HEAVY_CHARIOT',      'RESOURCE_HORSES',   'UNIT_HORSEMAN',           0.75),
('UNIT_GALLEY',             'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
('UNIT_QUADRIREME',         'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
('UNIT_CATAPULT',           'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
('UNIT_WARRIOR_MONK',       'RESOURCE_IRON',     'UNIT_SWORDSMAN',          0.75),
-- Medieval: 3/4 of a Man-at-Arms
('UNIT_PIKEMAN',            'RESOURCE_IRON',     'UNIT_MAN_AT_ARMS',        0.75),
('UNIT_CROSSBOWMAN',        'RESOURCE_IRON',     'UNIT_MAN_AT_ARMS',        0.75),
('UNIT_SKIRMISHER',         'RESOURCE_IRON',     'UNIT_MAN_AT_ARMS',        0.75),
('UNIT_TREBUCHET',          'RESOURCE_IRON',     'UNIT_MAN_AT_ARMS',        0.75),
('UNIT_LAHORE_NIHANG',      'RESOURCE_IRON',     'UNIT_MAN_AT_ARMS',        0.75),
-- Renaissance and Industrial: 3/4 of a Musketman, Frigate or Line Infantry
('UNIT_CARAVEL',            'RESOURCE_IRON',     'UNIT_MUSKETMAN',          0.75),
('UNIT_PIKE_AND_SHOT',      'RESOURCE_NITER',    'UNIT_MUSKETMAN',          0.75),
('UNIT_PRIVATEER',          'RESOURCE_NITER',    'UNIT_FRIGATE',            0.75),
('UNIT_FIELD_CANNON',       'RESOURCE_NITER',    'UNIT_LINE_INFANTRY',      0.75),
('UNIT_RANGER',             'RESOURCE_NITER',    'UNIT_LINE_INFANTRY',      0.75),
-- Modern to Information: 3/4 of an Infantry, Mechanized Infantry, Destroyer or Submarine
('UNIT_AT_CREW',            'RESOURCE_OIL',      'UNIT_INFANTRY',           0.75),
('UNIT_MACHINE_GUN',        'RESOURCE_OIL',      'UNIT_INFANTRY',           0.75),
('UNIT_SPEC_OPS',           'RESOURCE_OIL',      'UNIT_INFANTRY',           0.75),
('UNIT_MODERN_AT',          'RESOURCE_OIL',      'UNIT_MECHANIZED_INFANTRY', 0.75),
('UNIT_AIRCRAFT_CARRIER',   'RESOURCE_OIL',      'UNIT_DESTROYER',          0.75),
('UNIT_NUCLEAR_SUBMARINE',  'RESOURCE_URANIUM',  'UNIT_SUBMARINE',          0.75),
-- Unique units that replace nothing
('UNIT_EGYPTIAN_CHARIOT_ARCHER',  'RESOURCE_HORSES', 'UNIT_HORSEMAN',  0.75),
('UNIT_SCYTHIAN_HORSE_ARCHER',    'RESOURCE_HORSES', 'UNIT_HORSEMAN',  0.75),
('UNIT_CHINESE_CROUCHING_TIGER',  'RESOURCE_IRON',   'UNIT_MAN_AT_ARMS', 0.75),
('UNIT_INDIAN_VARU',              'RESOURCE_IRON',   'UNIT_HORSEMAN',  0.25),
('UNIT_MAPUCHE_MALON_RAIDER',     'RESOURCE_HORSES', 'UNIT_COURSER',   0.25),
('UNIT_CANADA_MOUNTIE',           'RESOURCE_HORSES', 'UNIT_CAVALRY',   0.25);

-- Unique units that replace one of the units above cost the same.
INSERT INTO MegaEarthUnitCosts (UnitType, ResourceType, Counterpart, Share)
SELECT r.CivUniqueUnitType, c.ResourceType, c.Counterpart, c.Share
FROM UnitReplaces r JOIN MegaEarthUnitCosts c ON c.UnitType = r.ReplacesUnitType JOIN Units u ON u.UnitType = r.CivUniqueUnitType
WHERE u.StrategicResource IS NULL AND r.CivUniqueUnitType NOT IN (SELECT UnitType FROM MegaEarthUnitCosts);

-- Unique units that are free although the unit they replace needs a resource: a quarter of it
-- (Rough Rider, Digger, U-Boat, Jong, Toa).
INSERT INTO MegaEarthUnitCosts (UnitType, ResourceType, Counterpart, Share)
SELECT r.CivUniqueUnitType, b.StrategicResource, b.UnitType, 0.25
FROM UnitReplaces r JOIN Units b ON b.UnitType = r.ReplacesUnitType JOIN Units u ON u.UnitType = r.CivUniqueUnitType
WHERE u.StrategicResource IS NULL AND b.StrategicResource IS NOT NULL AND r.CivUniqueUnitType NOT IN (SELECT UnitType FROM MegaEarthUnitCosts);

DELETE FROM MegaEarthUnitCosts WHERE UnitType NOT IN (SELECT UnitType FROM Units) OR Counterpart NOT IN (SELECT UnitType FROM Units_XP2);

INSERT OR IGNORE INTO Units_XP2 (UnitType) SELECT UnitType FROM MegaEarthUnitCosts;

UPDATE Units_XP2 SET
	ResourceCost = (SELECT MAX(1, CAST(ROUND(c.Share * x.ResourceCost) AS INTEGER))
		FROM MegaEarthUnitCosts c JOIN Units_XP2 x ON x.UnitType = c.Counterpart WHERE c.UnitType = Units_XP2.UnitType),
	ResourceMaintenanceAmount = (SELECT CASE WHEN x.ResourceMaintenanceAmount > 0 THEN MAX(1, CAST(ROUND(c.Share * x.ResourceMaintenanceAmount) AS INTEGER)) ELSE 0 END
		FROM MegaEarthUnitCosts c JOIN Units_XP2 x ON x.UnitType = c.Counterpart WHERE c.UnitType = Units_XP2.UnitType),
	ResourceMaintenanceType = (SELECT CASE WHEN x.ResourceMaintenanceAmount > 0 THEN c.ResourceType END
		FROM MegaEarthUnitCosts c JOIN Units_XP2 x ON x.UnitType = c.Counterpart WHERE c.UnitType = Units_XP2.UnitType)
WHERE UnitType IN (SELECT UnitType FROM MegaEarthUnitCosts);

UPDATE Units SET StrategicResource = (SELECT ResourceType FROM MegaEarthUnitCosts c WHERE c.UnitType = Units.UnitType)
WHERE UnitType IN (SELECT UnitType FROM MegaEarthUnitCosts);

DROP TABLE MegaEarthUnitCosts;
