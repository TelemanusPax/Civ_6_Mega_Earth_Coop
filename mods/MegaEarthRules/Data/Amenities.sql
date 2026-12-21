-- Three times the amenities from luxury resources and from Entertainment Complexes and Water Parks,
-- for an Earth on which every empire has many more cities.
--
-- A copy of a luxury resource gives 1 amenity to 12 cities instead of 4 (a city never gets more than one
-- from the same luxury), Montezuma's bonus 6 extra cities instead of 2.
UPDATE Resources SET Happiness = Happiness * 3 WHERE ResourceClassType = 'RESOURCECLASS_LUXURY';

-- The districts, their unique replacements and every building in them, then the bonuses for them.
UPDATE Districts SET Entertainment = Entertainment * 3
WHERE DistrictType IN ('DISTRICT_ENTERTAINMENT_COMPLEX', 'DISTRICT_WATER_ENTERTAINMENT_COMPLEX')
   OR DistrictType IN (SELECT CivUniqueDistrictType FROM DistrictReplaces WHERE ReplacesDistrictType IN ('DISTRICT_ENTERTAINMENT_COMPLEX', 'DISTRICT_WATER_ENTERTAINMENT_COMPLEX'));

UPDATE Buildings SET Entertainment = Entertainment * 3
WHERE PrereqDistrict IN ('DISTRICT_ENTERTAINMENT_COMPLEX', 'DISTRICT_WATER_ENTERTAINMENT_COMPLEX')
   OR PrereqDistrict IN (SELECT CivUniqueDistrictType FROM DistrictReplaces WHERE ReplacesDistrictType IN ('DISTRICT_ENTERTAINMENT_COMPLEX', 'DISTRICT_WATER_ENTERTAINMENT_COMPLEX'));

UPDATE ModifierArguments SET Value = CAST(Value * 3 AS INTEGER)
WHERE Name = 'Amount' AND ModifierId IN (
	'TRAIT_OWNED_LUXURY_EXTRA_AMENITIES',          -- Montezuma: luxuries reach more cities
	'TRAIT_NUSANTARA_COAST_ENTERTAINMENT',         -- Indonesia: Entertainment Complex on the coast
	'THERMALBATH_ADDAMENITIES',                    -- Thermal Bath next to a geothermal fissure
	'SPORTSMEDIA_STADIUMENTERTAINMENT',            -- Sports Media: Stadiums
	'GREATPERSON_EXTRA_REGIONAL_BUILDING_ENTERTAINMENT'); -- great person: Zoo, Stadium, Aquarium ...
