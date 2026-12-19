-- InGame. Which districts may go on the capital's resource tiles, as the game's own placement screen asks.
local city = Players[0]:GetCities():GetCapitalCity();
local out = {};
for _, name in ipairs({"CAMPUS", "INDUSTRIAL_ZONE", "NEIGHBORHOOD", "THEATER", "HOLY_SITE", "COMMERCIAL_HUB", "ENCAMPMENT", "HARBOR", "WATER_ENTERTAINMENT_COMPLEX", "ENTERTAINMENT_COMPLEX", "AQUEDUCT", "AERODROME", "SPACEPORT"}) do
	local t = {};
	t[CityOperationTypes.PARAM_DISTRICT_TYPE] = GameInfo.Districts["DISTRICT_" .. name].Hash;
	local r = CityManager.GetOperationTargets(city, CityOperationTypes.BUILD, t);
	local on = {};
	for _, i in pairs(r and r[CityOperationResults.PLOTS] or {}) do
		local plot = Map.GetPlotByIndex(i);
		if plot:GetResourceType() ~= -1 then on[#on + 1] = GameInfo.Resources[plot:GetResourceType()].ResourceType:sub(10) .. "@" .. plot:GetX() .. "," .. plot:GetY(); end
	end
	out[#out + 1] = name .. ": " .. table.concat(on, " ");
end
return table.concat(out, " | ");
