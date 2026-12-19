-- InGame. Strategic resources each city of player 0 gets, and the state of the test tiles.
local r, s = Players[0]:GetResources(), {};
for _, c in Players[0]:GetCities():Members() do
	local x = {};
	for _, e in ipairs(r:GetResourcesExtractedByCity(c:GetID(), ResultFormat.SUMMARY) or {}) do
		local g = GameInfo.Resources[e.ResourceType];
		if g.ResourceClassType == "RESOURCECLASS_STRATEGIC" then x[#x + 1] = g.ResourceType:sub(10) .. " " .. e.Amount .. (e.AreAnyPillaged and " pillaged" or ""); end
	end
	table.sort(x);
	s[#s + 1] = c:GetID() .. ": " .. table.concat(x, ", ");
end
for _, xy in ipairs({{46,49},{49,49},{47,53},{48,53},{50,53},{47,54},{48,54},{49,54}}) do
	local p = Map.GetPlot(xy[1], xy[2]);
	local y, d = {}, p:GetDistrictType();
	for row in GameInfo.Yields() do y[#y + 1] = p:GetYield(row.Index); end
	local done = "";
	if d >= 0 then local c = Cities.GetPlotPurchaseCity(p) or Cities.GetCityInPlot(p); local o = CityManager.GetDistrictAt(p); done = o and (o:IsComplete() and " done" or " building") .. (o:IsPillaged() and " pillaged" or "") or " ?"; end
	s[#s + 1] = xy[1] .. "," .. xy[2] .. " " .. (p:GetResourceType() >= 0 and GameInfo.Resources[p:GetResourceType()].ResourceType:sub(10) or "-") .. " / " .. (p:GetImprovementType() >= 0 and GameInfo.Improvements[p:GetImprovementType()].ImprovementType:sub(13) or "-")
		.. " / " .. (d >= 0 and GameInfo.Districts[d].DistrictType:sub(10) .. done or "-") .. " yields " .. table.concat(y, "/") .. (r:IsResourceExtractableAt(p) and " extractable" or " NOT extractable");
end
return table.concat(s, " | ");
