-- Longer eras. Replaces "Extended Eras" by p0kiehl and Zee; the balance values are theirs.

CREATE TABLE MegaEarthEras (
	EraType TEXT NOT NULL PRIMARY KEY,
	Tech REAL NOT NULL, Civic REAL NOT NULL, GreatPerson REAL NOT NULL,	-- cost factors
	MinTurns INTEGER, MaxTurns INTEGER);					-- length of the era on Standard speed

INSERT INTO MegaEarthEras (EraType, Tech, Civic, GreatPerson, MinTurns, MaxTurns) VALUES
('ERA_ANCIENT',     1.2, 1.4, 1.0, 52,   62),
('ERA_CLASSICAL',   1.5, 1.9, 1.3, 55,   62),
('ERA_MEDIEVAL',    1.9, 2.3, 1.5, 55,   60),
('ERA_RENAISSANCE', 2.1, 2.5, 1.7, 55,   60),
('ERA_INDUSTRIAL',  2.3, 2.9, 1.9, 55,   60),
('ERA_MODERN',      2.4, 3.1, 2.0, 50,   55),
('ERA_ATOMIC',      2.8, 3.3, 2.4, 52,   60),
('ERA_INFORMATION', 3.2, 3.5, 2.6, 48,   58),
('ERA_FUTURE',      3.4, 3.8, 2.8, NULL, NULL);

UPDATE Technologies SET Cost = ROUND(Cost * (SELECT Tech FROM MegaEarthEras e WHERE e.EraType = Technologies.EraType))
WHERE EraType IN (SELECT EraType FROM MegaEarthEras);
UPDATE Civics SET Cost = ROUND(Cost * (SELECT Civic FROM MegaEarthEras e WHERE e.EraType = Civics.EraType))
WHERE EraType IN (SELECT EraType FROM MegaEarthEras);
UPDATE Eras SET GreatPersonBaseCost = ROUND(GreatPersonBaseCost * (SELECT GreatPerson FROM MegaEarthEras e WHERE e.EraType = Eras.EraType))
WHERE EraType IN (SELECT EraType FROM MegaEarthEras);
UPDATE Eras_XP1 SET
	GameEraMinimumTurns = (SELECT MinTurns FROM MegaEarthEras e WHERE e.EraType = Eras_XP1.EraType),
	GameEraMaximumTurns = (SELECT MaxTurns FROM MegaEarthEras e WHERE e.EraType = Eras_XP1.EraType)
WHERE EraType IN (SELECT EraType FROM MegaEarthEras WHERE MinTurns IS NOT NULL);

-- The possible costs of shuffled technologies and civics: the future era, or every era with the Tech
-- and Civic Shuffle mode. The cost is part of the key, so the rows are rebuilt instead of updated.
CREATE TABLE MegaEarthRandomCosts (Type TEXT NOT NULL, Cost INTEGER NOT NULL, PRIMARY KEY (Type, Cost));

INSERT OR IGNORE INTO MegaEarthRandomCosts (Type, Cost)
SELECT r.TechnologyType, ROUND(r.Cost * e.Tech)
FROM TechnologyRandomCosts r JOIN Technologies t ON t.TechnologyType = r.TechnologyType JOIN MegaEarthEras e ON e.EraType = t.EraType;
DELETE FROM TechnologyRandomCosts WHERE TechnologyType IN (SELECT Type FROM MegaEarthRandomCosts);
INSERT INTO TechnologyRandomCosts (TechnologyType, Cost) SELECT Type, Cost FROM MegaEarthRandomCosts;

DELETE FROM MegaEarthRandomCosts;
INSERT OR IGNORE INTO MegaEarthRandomCosts (Type, Cost)
SELECT r.CivicType, ROUND(r.Cost * e.Civic)
FROM CivicRandomCosts r JOIN Civics c ON c.CivicType = r.CivicType JOIN MegaEarthEras e ON e.EraType = c.EraType;
DELETE FROM CivicRandomCosts WHERE CivicType IN (SELECT Type FROM MegaEarthRandomCosts);
INSERT INTO CivicRandomCosts (CivicType, Cost) SELECT Type, Cost FROM MegaEarthRandomCosts;

DROP TABLE MegaEarthRandomCosts;
DROP TABLE MegaEarthEras;

UPDATE Boosts SET Boost = 25;
UPDATE Projects SET CostProgressionParam1 = 2500 WHERE CostProgressionModel = 'COST_PROGRESSION_GAME_PROGRESS';

UPDATE GlobalParameters SET Value = 25  WHERE Name = 'CULTURE_PERCENTAGE_YIELD_PER_POP';
UPDATE GlobalParameters SET Value = 45  WHERE Name = 'SCIENCE_PERCENTAGE_YIELD_PER_POP';
UPDATE GlobalParameters SET Value = 40  WHERE Name IN ('CIVIC_COST_PERCENT_CHANGE_AFTER_GAME_ERA', 'TECH_COST_PERCENT_CHANGE_AFTER_GAME_ERA');
UPDATE GlobalParameters SET Value = 2.1 WHERE Name = 'CITY_GROWTH_EXPONENT';
UPDATE GlobalParameters SET Value = 30  WHERE Name = 'DIPLOMATIC_VICTORY_POINTS_REQUIRED' AND Value = 20;
UPDATE GlobalParameters SET Value = Value + 1 WHERE Name = 'THRESHOLD_SHIFT_PER_CITY';
UPDATE GlobalParameters SET Value = Value + 2 WHERE Name = 'THRESHOLD_SHIFT_PER_PAST_GOLDEN_AGE';

UPDATE Routes SET MovementCost = 0.75  WHERE RouteType = 'ROUTE_ANCIENT_ROAD';
UPDATE Routes SET MovementCost = 0.625 WHERE RouteType = 'ROUTE_MEDIEVAL_ROAD';
UPDATE Routes SET MovementCost = 0.5   WHERE RouteType = 'ROUTE_INDUSTRIAL_ROAD';
UPDATE Routes SET MovementCost = 0.375 WHERE RouteType = 'ROUTE_MODERN_ROAD';

-- The climate warms at the slower pace too.
UPDATE Maps_XP2 SET CO2For1DegreeTempRise = CO2For1DegreeTempRise * 3.25;

-- Years shown at the top of the screen. Online speed keeps the game's own calendar, as in the original.
DELETE FROM GameSpeed_Turns WHERE GameSpeedType IN ('GAMESPEED_QUICK', 'GAMESPEED_STANDARD', 'GAMESPEED_EPIC', 'GAMESPEED_MARATHON');
INSERT INTO GameSpeed_Turns (GameSpeedType, MonthIncrement, TurnsPerIncrement) VALUES
('GAMESPEED_QUICK',    900, 40), ('GAMESPEED_QUICK',    456,  40), ('GAMESPEED_QUICK',    264,  40), ('GAMESPEED_QUICK',    180,  15),
('GAMESPEED_QUICK',     60, 25), ('GAMESPEED_QUICK',     36,  30), ('GAMESPEED_QUICK',     24,  45), ('GAMESPEED_QUICK',     12,  95),
('GAMESPEED_STANDARD', 600, 60), ('GAMESPEED_STANDARD', 300,  60), ('GAMESPEED_STANDARD', 180,  60), ('GAMESPEED_STANDARD',  72,  62),
('GAMESPEED_STANDARD',  24, 58), ('GAMESPEED_STANDARD',  12, 132), ('GAMESPEED_STANDARD',   6,  68),
('GAMESPEED_EPIC',     420, 60), ('GAMESPEED_EPIC',     360,  30), ('GAMESPEED_EPIC',     240,  30), ('GAMESPEED_EPIC',     180,  60),
('GAMESPEED_EPIC',     120, 90), ('GAMESPEED_EPIC',      96,  20), ('GAMESPEED_EPIC',      48,  20), ('GAMESPEED_EPIC',      36,  20),
('GAMESPEED_EPIC',      24, 65), ('GAMESPEED_EPIC',      12,  85), ('GAMESPEED_EPIC',       6, 270),
('GAMESPEED_MARATHON', 240, 60), ('GAMESPEED_MARATHON', 180, 120), ('GAMESPEED_MARATHON', 144,  15), ('GAMESPEED_MARATHON',  96, 165),
('GAMESPEED_MARATHON',  60, 180), ('GAMESPEED_MARATHON', 24, 180), ('GAMESPEED_MARATHON',  12, 100), ('GAMESPEED_MARATHON',   6,  80),
('GAMESPEED_MARATHON',   3, 600);
