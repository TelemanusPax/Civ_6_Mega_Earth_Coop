-- InGame. Amenities of player 0's cities: how many cities get one from luxuries, and what the capital gets from
-- entertainment (Entertainment Complex 3 and Arena 6 with the rule, 1 and 2 without).
local p = Players[0];
local capital = p:GetCities():GetCapitalCity();
local lux, n = 0, 0;
for _, c in p:GetCities():Members() do
	n = n + 1;
	if c:GetGrowth():GetAmenitiesFromLuxuries() > 0 then lux = lux + 1; end
end
local g = capital:GetGrowth();
return n .. " cities, " .. lux .. " get amenities from luxuries | capital: luxuries " .. g:GetAmenitiesFromLuxuries()
	.. ", entertainment " .. g:GetAmenitiesFromEntertainment() .. ", arena " .. tostring(capital:GetBuildings():HasBuilding(GameInfo.Buildings["BUILDING_ARENA"].Index))
	.. ", EC " .. tostring(capital:GetDistricts():HasDistrict(GameInfo.Districts["DISTRICT_ENTERTAINMENT_COMPLEX"].Index));
