-- InGame. The tiles with strategic resources near the capital: what stands there, and their yields.
local city, out = Players[0]:GetCities():GetCapitalCity(), {};
for dy = -3, 3 do for dx = -3, 3 do
	local p = Map.GetPlotXYWithRangeCheck(city:GetX(), city:GetY(), dx, dy, 3);
	local r = p and p:GetOwner() == 0 and p:GetResourceType() ~= -1 and GameInfo.Resources[p:GetResourceType()];
	if r and r.ResourceClassType == "RESOURCECLASS_STRATEGIC" then
		local y, d, o = {}, p:GetDistrictType(), CityManager.GetDistrictAt(p);
		for row in GameInfo.Yields() do y[#y + 1] = p:GetYield(row.Index); end
		out[#out + 1] = p:GetX() .. "," .. p:GetY() .. " " .. r.ResourceType:sub(10) .. " / "
			.. (p:GetImprovementType() >= 0 and GameInfo.Improvements[p:GetImprovementType()].ImprovementType:sub(13) or "-") .. " / "
			.. (d >= 0 and GameInfo.Districts[d].DistrictType:sub(10) .. (o and o:IsComplete() and " done" or " building") or "-") .. " " .. table.concat(y, "/");
	end
end end
return table.concat(out, " | ");
