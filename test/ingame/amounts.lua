-- InGame. What player 0 gets per turn of each strategic resource, and what stands on the test tiles.
local out, r = {}, Players[0]:GetResources();
for _, n in ipairs({"HORSES", "IRON", "NITER", "COAL", "ALUMINUM", "OIL", "URANIUM"}) do
	local i = GameInfo.Resources["RESOURCE_" .. n].Index;
	out[#out + 1] = n .. "=" .. r:GetResourceAccumulationPerTurn(i);
end
for _, xy in ipairs({{46,49},{49,49},{47,53},{48,53},{50,53},{47,54},{48,54},{49,54}}) do
	local p = Map.GetPlot(xy[1], xy[2]);
	local y = {};
	for row in GameInfo.Yields() do y[#y + 1] = p:GetYield(row.Index); end
	local d = p:GetDistrictType();
	out[#out + 1] = xy[1] .. "," .. xy[2] .. " res " .. (p:GetResourceType() >= 0 and GameInfo.Resources[p:GetResourceType()].ResourceType:sub(10) or "-") .. " x" .. p:GetResourceCount()
		.. " imp " .. (p:GetImprovementType() >= 0 and GameInfo.Improvements[p:GetImprovementType()].ImprovementType:sub(13) or "-")
		.. " dist " .. (d >= 0 and GameInfo.Districts[d].DistrictType:sub(10) or "-") .. " yields " .. table.concat(y, "/");
end
return table.concat(out, " | ");
