-- Militia: a melee unit of last resort for every era that has a new melee infantry, for every civilization.
-- Part of the unit cost rule: when a player has no strategic resources left, it can still raise a militia
-- instead of throwing Scouts at the enemy. See docs/rules.md.
--
-- * Unlocked in the civics tree, by a civic of the same era as that era's melee infantry (Swordsman,
--   Man-at-Arms, Musketman, Line Infantry, Infantry, Mechanized Infantry) and of about the same cost as its
--   technology: Military Training, Feudalism, Humanism, Nationalism, Mobilization, Globalization.
--   The last one stays in the Information era: it is stronger than the Infantry of the Atomic era.
-- * Combat strength one third of the way from the melee infantry of the era before to this era's:
--   slightly stronger than the old one, much weaker than the new one.
-- * Same production cost as this era's melee infantry, no strategic resource, half its gold upkeep
--   (rounded up). Cannot be bought with gold.
-- * Upgrades to the next militia only, never to a regular unit, and like any unit can no longer be built
--   once the next one can.

CREATE TABLE MegaEarthMilitia (UnitType TEXT PRIMARY KEY, Era TEXT, Previous TEXT, Model TEXT, Next TEXT, Number INTEGER, Civic TEXT);
INSERT INTO MegaEarthMilitia (UnitType, Era, Previous, Model, Next, Number, Civic) VALUES
('UNIT_MEGAEARTH_MILITIA_CLASSICAL',   'CLASSICAL',   'UNIT_WARRIOR',       'UNIT_SWORDSMAN',           'UNIT_MEGAEARTH_MILITIA_MEDIEVAL',    1, 'CIVIC_MILITARY_TRAINING'),
('UNIT_MEGAEARTH_MILITIA_MEDIEVAL',    'MEDIEVAL',    'UNIT_SWORDSMAN',     'UNIT_MAN_AT_ARMS',         'UNIT_MEGAEARTH_MILITIA_RENAISSANCE', 2, 'CIVIC_FEUDALISM'),
('UNIT_MEGAEARTH_MILITIA_RENAISSANCE', 'RENAISSANCE', 'UNIT_MAN_AT_ARMS',   'UNIT_MUSKETMAN',           'UNIT_MEGAEARTH_MILITIA_INDUSTRIAL',  3, 'CIVIC_HUMANISM'),
('UNIT_MEGAEARTH_MILITIA_INDUSTRIAL',  'INDUSTRIAL',  'UNIT_MUSKETMAN',     'UNIT_LINE_INFANTRY',       'UNIT_MEGAEARTH_MILITIA_MODERN',      4, 'CIVIC_NATIONALISM'),
('UNIT_MEGAEARTH_MILITIA_MODERN',      'MODERN',      'UNIT_LINE_INFANTRY', 'UNIT_INFANTRY',            'UNIT_MEGAEARTH_MILITIA_INFORMATION', 5, 'CIVIC_MOBILIZATION'),
('UNIT_MEGAEARTH_MILITIA_INFORMATION', 'INFORMATION', 'UNIT_INFANTRY',      'UNIT_MECHANIZED_INFANTRY', NULL,                                 6, 'CIVIC_GLOBALIZATION');

INSERT INTO Types (Type, Kind) SELECT UnitType, 'KIND_UNIT' FROM MegaEarthMilitia;

INSERT INTO Units (UnitType, Name, Description, BaseSightRange, BaseMoves, Combat, Domain, FormationClass, Cost,
	PromotionClass, PrereqCivic, PurchaseYield, MustPurchase, Maintenance, ZoneOfControl, AdvisorType, CanTrain,
	CostProgressionModel, CostProgressionParam1, AllowBarbarians, CanCapture)
SELECT m.UnitType, 'LOC_' || m.UnitType || '_NAME', 'LOC_' || m.UnitType || '_DESCRIPTION', b.BaseSightRange, 2,
	p.Combat + CAST(ROUND((b.Combat - p.Combat) / 3.0) AS INTEGER), 'DOMAIN_LAND', 'FORMATION_CLASS_LAND_COMBAT', b.Cost,
	'PROMOTION_CLASS_MELEE', m.Civic, NULL, 0, (b.Maintenance + 1) / 2, 1, 'ADVISOR_CONQUEST', 1,
	'NO_COST_PROGRESSION', 0, 0, 1
FROM MegaEarthMilitia m JOIN Units b ON b.UnitType = m.Model JOIN Units p ON p.UnitType = m.Previous;

INSERT INTO Units_XP2 (UnitType) SELECT UnitType FROM MegaEarthMilitia;

INSERT INTO TypeTags (Type, Tag) SELECT UnitType, 'CLASS_MELEE' FROM MegaEarthMilitia;

INSERT INTO UnitUpgrades (Unit, UpgradeUnit) SELECT UnitType, Next FROM MegaEarthMilitia WHERE Next IS NOT NULL;

-- For the AI: a land combat unit that holds a line, never an explorer.
INSERT INTO UnitAiInfos (UnitType, AiType) SELECT UnitType, 'UNITAI_COMBAT' FROM MegaEarthMilitia;
INSERT INTO UnitAiInfos (UnitType, AiType) SELECT UnitType, 'UNITTYPE_LAND_COMBAT' FROM MegaEarthMilitia;
INSERT INTO UnitAiInfos (UnitType, AiType) SELECT UnitType, 'UNITTYPE_MELEE' FROM MegaEarthMilitia;

-- No gold purchase: the game lets every buildable unit be bought with gold (an empty PurchaseYield does not stop it),
-- so the gold price of every militia is made 1000 times higher for every player. Faith purchase, where the game allows
-- it for melee units (Grand Master's Chapel), is left as it is.
INSERT INTO Modifiers (ModifierId, ModifierType)
SELECT 'MEGAEARTH_NOBUY_' || UnitType, 'MODIFIER_PLAYER_CITIES_ADJUST_UNIT_PURCHASE_COST' FROM MegaEarthMilitia;
INSERT INTO ModifierArguments (ModifierId, Name, Value) SELECT 'MEGAEARTH_NOBUY_' || UnitType, 'UnitType', UnitType FROM MegaEarthMilitia;
INSERT INTO ModifierArguments (ModifierId, Name, Value) SELECT 'MEGAEARTH_NOBUY_' || UnitType, 'Amount', '-99900' FROM MegaEarthMilitia;
INSERT INTO Modifiers (ModifierId, ModifierType)
SELECT 'MEGAEARTH_NOBUY_ALL_' || UnitType, 'MODIFIER_ALL_PLAYERS_ATTACH_MODIFIER' FROM MegaEarthMilitia;
INSERT INTO ModifierArguments (ModifierId, Name, Value)
SELECT 'MEGAEARTH_NOBUY_ALL_' || UnitType, 'ModifierId', 'MEGAEARTH_NOBUY_' || UnitType FROM MegaEarthMilitia;
INSERT INTO GameModifiers (ModifierId) SELECT 'MEGAEARTH_NOBUY_ALL_' || UnitType FROM MegaEarthMilitia;

DROP TABLE MegaEarthMilitia;
