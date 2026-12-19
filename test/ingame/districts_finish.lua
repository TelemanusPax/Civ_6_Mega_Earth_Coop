-- Gameplay. Puts a finished district on each strategic resource near the capital. With IMPROVE = true the usual
-- improvement instead, to compare. More than seven get a Neighborhood. Run districts_setup.lua first.
local p = Players[0];
local city = p:GetCities():GetCapitalCity();
local land = {"CAMPUS", "INDUSTRIAL_ZONE", "THEATER", "HOLY_SITE", "COMMERCIAL_HUB", "ENCAMPMENT", "ENTERTAINMENT_COMPLEX"};
local improvement = {HORSES = "PASTURE", IRON = "MINE", NITER = "MINE", COAL = "MINE", ALUMINUM = "MINE", URANIUM = "MINE", OIL = "OIL_WELL"};
local out, n = {}, 1;
for dy = -3, 3 do for dx = -3, 3 do
	local plot = Map.GetPlotXYWithRangeCheck(city:GetX(), city:GetY(), dx, dy, 3);
	local r = plot and plot:GetOwner() == 0 and plot:GetResourceType() ~= -1 and GameInfo.Resources[plot:GetResourceType()];
	if r and r.ResourceClassType == "RESOURCECLASS_STRATEGIC" and not plot:IsCity() then
		local name = r.ResourceType:sub(10);
		local what;
		if IMPROVE then
			what = plot:IsWater() and "OFFSHORE_OIL_RIG" or improvement[name];
			ImprovementBuilder.SetImprovementType(plot, GameInfo.Improvements["IMPROVEMENT_" .. what].Index, 0);
		else
			what = plot:IsWater() and "HARBOR" or land[n] or "NEIGHBORHOOD";
			if not plot:IsWater() then n = n + 1; end
			ImprovementBuilder.SetImprovementType(plot, -1);
			city:GetBuildQueue():CreateIncompleteDistrict(GameInfo.Districts["DISTRICT_" .. what].Index, plot:GetIndex(), 100);
		end
		out[#out + 1] = name .. " " .. what .. "@" .. plot:GetX() .. "," .. plot:GetY();
	end
end end
return table.concat(out, " | ");
