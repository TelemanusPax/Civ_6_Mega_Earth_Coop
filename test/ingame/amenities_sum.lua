-- InGame. Total amenities from luxuries over player 0's cities, and the capital's from entertainment.
local p, sum = Players[0], 0;
for _, c in p:GetCities():Members() do sum = sum + c:GetGrowth():GetAmenitiesFromLuxuries(); end
return "luxury total " .. sum .. " | capital entertainment " .. p:GetCities():GetCapitalCity():GetGrowth():GetAmenitiesFromEntertainment();
