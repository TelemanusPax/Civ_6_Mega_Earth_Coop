-- Adds a "Remove <district>" project for every district a city can build more than once per empire.
-- Replaces "Removable Districts" by TC and qqqbbb.
--
-- Only humans get the projects, so the AI cannot waste production on them. UI/RemoveDistrict.lua
-- and Scripts/RemoveDistrictGameplay.lua take the district away once the project is finished.

CREATE TABLE MegaEarthRemovableDistricts (
	DistrictType TEXT NOT NULL PRIMARY KEY,
	ProjectType TEXT NOT NULL,
	ModifierId TEXT NOT NULL,
	FOREIGN KEY (DistrictType) REFERENCES Districts(DistrictType) ON DELETE CASCADE ON UPDATE CASCADE);

-- A civilization's own version of a district (Hansa, Lavra, ...) shares the project of the normal one.
INSERT INTO MegaEarthRemovableDistricts (DistrictType, ProjectType, ModifierId)
SELECT DistrictType, 'PROJECT_MEGAEARTH_REMOVE_' || DistrictType, 'MEGAEARTH_ALLOW_REMOVE_' || DistrictType
FROM Districts
WHERE RequiresPlacement = 1 AND MaxPerPlayer < 0 AND InternalOnly = 0
	AND DistrictType NOT IN (SELECT CivUniqueDistrictType FROM DistrictReplaces);

INSERT INTO Types (Type, Kind) SELECT ProjectType, 'KIND_PROJECT' FROM MegaEarthRemovableDistricts;

-- Costs half as much as a new district at the same point of the game.
INSERT INTO Projects (ProjectType, Name, ShortName, Description, Cost, CostProgressionModel, CostProgressionParam1,
	PrereqDistrict, AdvisorType, UnlocksFromEffect)
SELECT r.ProjectType, 'LOC_MEGAEARTH_REMOVE_' || d.Name, 'LOC_MEGAEARTH_REMOVE_' || d.Name, 'LOC_MEGAEARTH_REMOVE_DISTRICT_DESCRIPTION',
	27, 'COST_PROGRESSION_GAME_PROGRESS', 900, r.DistrictType, 'ADVISOR_GENERIC', 1
FROM MegaEarthRemovableDistricts r JOIN Districts d ON d.DistrictType = r.DistrictType;

INSERT INTO Types (Type, Kind) VALUES ('MODIFIER_MEGAEARTH_PLAYER_ALLOW_PROJECT', 'KIND_MODIFIER');
INSERT INTO DynamicModifiers (ModifierType, CollectionType, EffectType)
VALUES ('MODIFIER_MEGAEARTH_PLAYER_ALLOW_PROJECT', 'COLLECTION_OWNER', 'EFFECT_ADD_PLAYER_PROJECT_AVAILABILITY');

INSERT INTO Modifiers (ModifierId, ModifierType, OwnerRequirementSetId)
SELECT ModifierId, 'MODIFIER_MEGAEARTH_PLAYER_ALLOW_PROJECT', 'PLAYER_IS_HUMAN' FROM MegaEarthRemovableDistricts;
INSERT INTO ModifierArguments (ModifierId, Name, Value) SELECT ModifierId, 'ProjectType', ProjectType FROM MegaEarthRemovableDistricts;
INSERT INTO TraitModifiers (TraitType, ModifierId) SELECT 'TRAIT_LEADER_MAJOR_CIV', ModifierId FROM MegaEarthRemovableDistricts;
