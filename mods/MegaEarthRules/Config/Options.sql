-- One switch per rule, in the advanced game setup. Everything is on by default except the last era.
INSERT INTO Parameters (Key1, Key2, ParameterId, Name, Description, Domain, DefaultValue, ConfigurationGroup, ConfigurationId, GroupId, SortIndex) VALUES
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthEras',      'LOC_MEGAEARTH_ERAS_NAME',      'LOC_MEGAEARTH_ERAS_DESCRIPTION',      'bool', 1, 'Game', 'MEGAEARTH_ERAS',      'AdvancedOptions', 1000),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthMovement',  'LOC_MEGAEARTH_MOVEMENT_NAME',  'LOC_MEGAEARTH_MOVEMENT_DESCRIPTION',  'bool', 1, 'Game', 'MEGAEARTH_MOVEMENT',  'AdvancedOptions', 1010),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthUpkeep',    'LOC_MEGAEARTH_UPKEEP_NAME',    'LOC_MEGAEARTH_UPKEEP_DESCRIPTION',    'bool', 1, 'Game', 'MEGAEARTH_UPKEEP',    'AdvancedOptions', 1020),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthLoyalty',   'LOC_MEGAEARTH_LOYALTY_NAME',   'LOC_MEGAEARTH_LOYALTY_DESCRIPTION',   'bool', 1, 'Game', 'MEGAEARTH_LOYALTY',   'AdvancedOptions', 1030),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthDistricts', 'LOC_MEGAEARTH_DISTRICTS_NAME', 'LOC_MEGAEARTH_DISTRICTS_DESCRIPTION', 'bool', 1, 'Game', 'MEGAEARTH_DISTRICTS', 'AdvancedOptions', 1040),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthBuilders',  'LOC_MEGAEARTH_BUILDERS_NAME',  'LOC_MEGAEARTH_BUILDERS_DESCRIPTION',  'bool', 1, 'Game', 'MEGAEARTH_BUILDERS',  'AdvancedOptions', 1042),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthResourceDistricts', 'LOC_MEGAEARTH_RESOURCE_DISTRICTS_NAME', 'LOC_MEGAEARTH_RESOURCE_DISTRICTS_DESCRIPTION', 'bool', 1, 'Game', 'MEGAEARTH_RESOURCE_DISTRICTS', 'AdvancedOptions', 1044),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthUnitCosts', 'LOC_MEGAEARTH_UNIT_COSTS_NAME', 'LOC_MEGAEARTH_UNIT_COSTS_DESCRIPTION', 'bool', 1, 'Game', 'MEGAEARTH_UNIT_COSTS', 'AdvancedOptions', 1045),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthMilitia',   'LOC_MEGAEARTH_MILITIA_NAME',   'LOC_MEGAEARTH_MILITIA_DESCRIPTION',   'bool', 1, 'Game', 'MEGAEARTH_MILITIA',   'AdvancedOptions', 1045),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthAmenities', 'LOC_MEGAEARTH_AMENITIES_NAME', 'LOC_MEGAEARTH_AMENITIES_DESCRIPTION', 'bool', 1, 'Game', 'MEGAEARTH_AMENITIES', 'AdvancedOptions', 1046),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthRange',     'LOC_MEGAEARTH_RANGE_NAME',     'LOC_MEGAEARTH_RANGE_DESCRIPTION',     'bool', 1, 'Game', 'MEGAEARTH_RANGE',     'AdvancedOptions', 1047),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthSight',     'LOC_MEGAEARTH_SIGHT_NAME',     'LOC_MEGAEARTH_SIGHT_DESCRIPTION',     'bool', 1, 'Game', 'MEGAEARTH_SIGHT',     'AdvancedOptions', 1048),
('Ruleset', 'RULESET_EXPANSION_2', 'MegaEarthLastEra',   'LOC_MEGAEARTH_LAST_ERA_NAME',  'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION',  'MegaEarthLastEras', 0, 'Game', 'MEGAEARTH_LAST_ERA', 'AdvancedOptions', 1050);

INSERT INTO DomainValues (Domain, Value, Name, Description, SortIndex) VALUES
('MegaEarthLastEras', 0, 'LOC_MEGAEARTH_LAST_ERA_NONE', 'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 0),
('MegaEarthLastEras', 2, 'LOC_ERA_CLASSICAL_NAME',   'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 2),
('MegaEarthLastEras', 3, 'LOC_ERA_MEDIEVAL_NAME',    'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 3),
('MegaEarthLastEras', 4, 'LOC_ERA_RENAISSANCE_NAME', 'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 4),
('MegaEarthLastEras', 5, 'LOC_ERA_INDUSTRIAL_NAME',  'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 5),
('MegaEarthLastEras', 6, 'LOC_ERA_MODERN_NAME',      'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 6),
('MegaEarthLastEras', 7, 'LOC_ERA_ATOMIC_NAME',      'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 7),
('MegaEarthLastEras', 8, 'LOC_ERA_INFORMATION_NAME', 'LOC_MEGAEARTH_LAST_ERA_DESCRIPTION', 8);
