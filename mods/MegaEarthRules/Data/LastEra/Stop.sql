-- Ends technology, culture and the game's eras after a chosen era. Off unless the host picks a last
-- era in the game setup. Replaces "Real Era Stop" by Infixo, whose notes on what the game does and
-- does not survive made this possible.
--
-- A technology without prerequisites can be researched from the first turn, and so can everything
-- that needs a technology that no longer exists be built. So later content is taken out completely,
-- the way the game's own scenarios do it: deleting a type removes every row that depends on it.

CREATE VIEW MegaEarthLastEra AS
	SELECT EraType FROM Eras WHERE ChronologyIndex = (SELECT CAST(Value AS INTEGER) FROM GlobalParameters WHERE Name = 'MEGAEARTH_LAST_ERA');
CREATE VIEW MegaEarthLaterEras AS
	SELECT EraType FROM Eras WHERE ChronologyIndex > (SELECT CAST(Value AS INTEGER) FROM GlobalParameters WHERE Name = 'MEGAEARTH_LAST_ERA');
CREATE TABLE MegaEarthGone (Type TEXT NOT NULL PRIMARY KEY);

-------------------------------------------------------------------------------------------------
-- Ships must still be able to cross the ocean. If the last era is before the Renaissance,
-- Cartography becomes the last technology of that era, without its ships.
-------------------------------------------------------------------------------------------------
INSERT INTO MegaEarthGone (Type) SELECT UnitType FROM Units
WHERE PrereqTech = 'TECH_CARTOGRAPHY' AND 'ERA_RENAISSANCE' IN MegaEarthLaterEras;
INSERT OR IGNORE INTO TechnologyPrereqs (Technology, PrereqTech)
SELECT 'TECH_CARTOGRAPHY', 'TECH_SHIPBUILDING' WHERE 'ERA_RENAISSANCE' IN MegaEarthLaterEras;
UPDATE Technologies SET
	Cost = (SELECT MAX(t.Cost) FROM Technologies t WHERE t.EraType IN MegaEarthLastEra),
	EraType = (SELECT EraType FROM MegaEarthLastEra)
WHERE TechnologyType = 'TECH_CARTOGRAPHY' AND 'ERA_RENAISSANCE' IN MegaEarthLaterEras;

-------------------------------------------------------------------------------------------------
-- Kept, because other parts of the game look them up by name. They wait for the final, repeatable
-- technology or civic: resources that are already on the map, the Aerodrome (spies can flee through
-- one) and planting woods.
-------------------------------------------------------------------------------------------------
CREATE TABLE MegaEarthLaterTech (Type TEXT NOT NULL PRIMARY KEY);
INSERT INTO MegaEarthLaterTech (Type) SELECT TechnologyType FROM Technologies
WHERE EraType IN MegaEarthLaterEras AND TechnologyType <> 'TECH_FUTURE_TECH';
INSERT INTO MegaEarthLaterTech (Type) SELECT CivicType FROM Civics
WHERE EraType IN MegaEarthLaterEras AND CivicType <> 'CIVIC_FUTURE_CIVIC';

UPDATE Resources SET PrereqTech = 'TECH_FUTURE_TECH' WHERE PrereqTech IN MegaEarthLaterTech;
UPDATE Resources SET PrereqCivic = 'CIVIC_FUTURE_CIVIC' WHERE PrereqCivic IN MegaEarthLaterTech;
UPDATE Resource_Harvests SET PrereqTech = 'TECH_FUTURE_TECH' WHERE PrereqTech IN MegaEarthLaterTech;
UPDATE Features SET AddCivic = 'CIVIC_FUTURE_CIVIC' WHERE AddCivic IN MegaEarthLaterTech;
UPDATE Features SET RemoveTech = 'TECH_FUTURE_TECH' WHERE RemoveTech IN MegaEarthLaterTech;
UPDATE Districts SET PrereqTech = 'TECH_FUTURE_TECH' WHERE DistrictType = 'DISTRICT_AERODROME' AND PrereqTech IN MegaEarthLaterTech;

-------------------------------------------------------------------------------------------------
-- Everything that is gone
-------------------------------------------------------------------------------------------------
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT Type FROM MegaEarthLaterTech;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT DistrictType FROM Districts
WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT ImprovementType FROM Improvements
WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT BuildingType FROM Buildings
WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone OR PrereqDistrict IN MegaEarthGone OR AdjacentDistrict IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT BuildingType FROM Buildings
WHERE PrereqDistrict = 'DISTRICT_AERODROME' AND (SELECT PrereqTech FROM Districts WHERE DistrictType = 'DISTRICT_AERODROME') = 'TECH_FUTURE_TECH';
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT UnitType FROM Units
WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone OR PrereqDistrict IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT ProjectType FROM Projects
WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone OR PrereqDistrict IN MegaEarthGone OR RequiredBuilding IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT ProjectType FROM Projects_XP2 WHERE RequiredBuilding IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT RouteType FROM Routes_XP2 WHERE PrereqTech IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT RouteType FROM Routes WHERE PrereqEra IN MegaEarthLaterEras;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT PolicyType FROM Policies WHERE PrereqCivic IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT GovernmentType FROM Governments WHERE PrereqCivic IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT GreatPersonIndividualType FROM GreatPersonIndividuals WHERE EraType IN MegaEarthLaterEras;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT GreatWorkType FROM GreatWorks WHERE GreatPersonIndividualType IN MegaEarthGone;
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT ResolutionType FROM Resolutions WHERE EarliestEra IN MegaEarthLaterEras;
-- The science victory needs its last project.
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT 'VICTORY_TECHNOLOGY' WHERE 'PROJECT_LAUNCH_EXOPLANET_EXPEDITION' IN MegaEarthGone;

-------------------------------------------------------------------------------------------------
-- Great people who boost or grant something that is gone do it with something earlier instead
-------------------------------------------------------------------------------------------------
UPDATE ModifierArguments SET Value = (SELECT EraType FROM MegaEarthLastEra)
WHERE Name IN ('StartEraType', 'EndEraType') AND Value IN MegaEarthLaterEras;

UPDATE ModifierArguments SET Value = (SELECT TechnologyType FROM Technologies
	WHERE EraType IN MegaEarthLastEra AND TechnologyType <> 'TECH_FUTURE_TECH' ORDER BY Cost DESC, TechnologyType LIMIT 1)
WHERE Name = 'TechType' AND Value IN MegaEarthGone AND ModifierId IN (SELECT ModifierId FROM GreatPersonIndividualActionModifiers);

-- The unit that would be upgraded to the missing one, up to three steps back.
UPDATE ModifierArguments SET Value = IFNULL((SELECT u.Unit FROM UnitUpgrades u WHERE u.UpgradeUnit = ModifierArguments.Value
	ORDER BY u.Unit IN (SELECT CivUniqueUnitType FROM UnitReplaces), u.Unit LIMIT 1), Value)
WHERE Name = 'UnitType' AND Value IN MegaEarthGone AND ModifierId IN (SELECT ModifierId FROM GreatPersonIndividualActionModifiers);
UPDATE ModifierArguments SET Value = IFNULL((SELECT u.Unit FROM UnitUpgrades u WHERE u.UpgradeUnit = ModifierArguments.Value
	ORDER BY u.Unit IN (SELECT CivUniqueUnitType FROM UnitReplaces), u.Unit LIMIT 1), Value)
WHERE Name = 'UnitType' AND Value IN MegaEarthGone AND ModifierId IN (SELECT ModifierId FROM GreatPersonIndividualActionModifiers);
UPDATE ModifierArguments SET Value = IFNULL((SELECT u.Unit FROM UnitUpgrades u WHERE u.UpgradeUnit = ModifierArguments.Value
	ORDER BY u.Unit IN (SELECT CivUniqueUnitType FROM UnitReplaces), u.Unit LIMIT 1), Value)
WHERE Name = 'UnitType' AND Value IN MegaEarthGone AND ModifierId IN (SELECT ModifierId FROM GreatPersonIndividualActionModifiers);

-------------------------------------------------------------------------------------------------
-- References by name, which deleting a type does not clean up
-------------------------------------------------------------------------------------------------
-- A condition on something that is gone can never be true. "It is the Future era" says the same in
-- words the game still knows, and keeps every set of conditions working as before.
CREATE TABLE MegaEarthNeverTrue (RequirementId TEXT NOT NULL PRIMARY KEY);
INSERT OR IGNORE INTO MegaEarthNeverTrue (RequirementId) SELECT RequirementId FROM RequirementArguments WHERE Value IN MegaEarthGone;
DELETE FROM RequirementArguments WHERE RequirementId IN MegaEarthNeverTrue;
UPDATE Requirements SET RequirementType = 'REQUIREMENT_GAME_ERA_IS' WHERE RequirementId IN MegaEarthNeverTrue;
INSERT INTO RequirementArguments (RequirementId, Name, Value) SELECT RequirementId, 'EraType', 'ERA_FUTURE' FROM MegaEarthNeverTrue;

-- The only bonus that names several buildings at once.
UPDATE ModifierArguments SET Value = REPLACE(Value, ',BUILDING_STAR_FORT', '') WHERE 'BUILDING_STAR_FORT' IN MegaEarthGone;
UPDATE ModifierArguments SET Value = REPLACE(Value, ',BUILDING_CASTLE', '') WHERE 'BUILDING_CASTLE' IN MegaEarthGone;

-- An effect on something that is gone does nothing. Effects can be handed out by other effects.
DELETE FROM Modifiers WHERE ModifierId IN (SELECT ModifierId FROM ModifierArguments WHERE Value IN MegaEarthGone);
DELETE FROM Modifiers WHERE ModifierId IN (SELECT ModifierId FROM ModifierArguments
	WHERE Name = 'ModifierId' AND Value NOT IN (SELECT ModifierId FROM Modifiers));
DELETE FROM Modifiers WHERE ModifierId IN (SELECT ModifierId FROM ModifierArguments
	WHERE Name = 'ModifierId' AND Value NOT IN (SELECT ModifierId FROM Modifiers));

DELETE FROM AiFavoredItems WHERE Item IN MegaEarthGone;
DELETE FROM Adjacency_YieldChanges WHERE PrereqTech IN MegaEarthGone OR PrereqCivic IN MegaEarthGone;
DELETE FROM Adjacent_AppealYieldChanges WHERE BuildingType IN MegaEarthGone;

-- World Congress competitions that can no longer be scored, such as the space station.
INSERT OR IGNORE INTO MegaEarthGone (Type) SELECT EmergencyType FROM EmergencyScoreSources WHERE FromProject IN MegaEarthGone;

DELETE FROM Types WHERE Type IN MegaEarthGone;

-- The Patronage resolution needs great people to be left, so not in the last era.
UPDATE Resolutions SET LatestEra = (SELECT EraType FROM Eras
	WHERE ChronologyIndex = (SELECT e.ChronologyIndex - 1 FROM Eras e WHERE e.EraType IN MegaEarthLastEra))
WHERE ResolutionType = 'WC_RES_PATRONAGE' AND (LatestEra IS NULL OR LatestEra IN MegaEarthLaterEras OR LatestEra IN MegaEarthLastEra);

-------------------------------------------------------------------------------------------------
-- The final, repeatable technology and civic come after everything else in the last era
-------------------------------------------------------------------------------------------------
UPDATE Technologies_XP2 SET RandomPrereqs = 0, HiddenUntilPrereqComplete = 0 WHERE TechnologyType = 'TECH_FUTURE_TECH';
DELETE FROM TechnologyRandomCosts WHERE TechnologyType = 'TECH_FUTURE_TECH';
DELETE FROM TechnologyPrereqs WHERE Technology = 'TECH_FUTURE_TECH';
INSERT INTO TechnologyPrereqs (Technology, PrereqTech)
SELECT 'TECH_FUTURE_TECH', TechnologyType FROM Technologies
WHERE EraType IN MegaEarthLastEra AND TechnologyType NOT IN (SELECT PrereqTech FROM TechnologyPrereqs);
UPDATE Technologies SET
	Cost = ROUND(1.5 * (SELECT MAX(t.Cost) FROM Technologies t WHERE t.EraType IN MegaEarthLastEra)),
	EraType = (SELECT EraType FROM MegaEarthLastEra)
WHERE TechnologyType = 'TECH_FUTURE_TECH';

UPDATE Civics_XP2 SET RandomPrereqs = 0, HiddenUntilPrereqComplete = 0 WHERE CivicType = 'CIVIC_FUTURE_CIVIC';
DELETE FROM CivicRandomCosts WHERE CivicType = 'CIVIC_FUTURE_CIVIC';
DELETE FROM CivicPrereqs WHERE Civic = 'CIVIC_FUTURE_CIVIC';
INSERT INTO CivicPrereqs (Civic, PrereqCivic)
SELECT 'CIVIC_FUTURE_CIVIC', CivicType FROM Civics
WHERE EraType IN MegaEarthLastEra AND CivicType NOT IN (SELECT PrereqCivic FROM CivicPrereqs);
UPDATE Civics SET
	Cost = ROUND(1.5 * (SELECT MAX(c.Cost) FROM Civics c WHERE c.EraType IN MegaEarthLastEra)),
	EraType = (SELECT EraType FROM MegaEarthLastEra)
WHERE CivicType = 'CIVIC_FUTURE_CIVIC';

-- The world stays in its last era.
DELETE FROM Eras_XP1 WHERE EraType IN MegaEarthLaterEras;
UPDATE Eras_XP1 SET GameEraMinimumTurns = NULL, GameEraMaximumTurns = NULL WHERE EraType IN MegaEarthLastEra;

-- Stretch the calendar, so that the last turn is at the end of the last era instead of in 2050.
-- In two steps, because the number of months is part of the key.
UPDATE GameSpeed_Turns SET MonthIncrement = -MAX(1, ROUND(MonthIncrement
	* (4000 + (SELECT CAST(Value AS INTEGER) FROM GlobalParameters WHERE Name = 'MEGAEARTH_LAST_YEAR')) / 6050.0));
UPDATE GameSpeed_Turns SET MonthIncrement = -MonthIncrement;

DROP TABLE MegaEarthNeverTrue;
DROP TABLE MegaEarthLaterTech;
DROP TABLE MegaEarthGone;
DROP VIEW MegaEarthLaterEras;
DROP VIEW MegaEarthLastEra;
