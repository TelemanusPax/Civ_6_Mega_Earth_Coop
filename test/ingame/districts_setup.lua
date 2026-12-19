-- Gameplay. Gives player 0 every technology and puts each strategic resource on a free tile of the capital.
local p = Players[0];
local techs, civics = p:GetTechs(), p:GetCulture();
for row in GameInfo.Technologies() do techs:SetTech(row.Index, true); end
for row in GameInfo.Civics() do civics:SetCivic(row.Index, true); end
local city = p:GetCities():GetCapitalCity();
city:ChangePopulation(30);
local land = {"HORSES", "IRON", "NITER", "COAL", "ALUMINUM", "OIL", "URANIUM"};
local out, n, water = {}, 1, false;
for dy = -3, 3 do for dx = -3, 3 do
	local plot = Map.GetPlotXYWithRangeCheck(city:GetX(), city:GetY(), dx, dy, 3);
	if plot and plot:GetOwner() == 0 and plot:GetDistrictType() == -1 and plot:GetUnitCount() == 0 and not plot:IsMountain() then
		local what;
		if plot:IsWater() then
			if not water and not plot:IsLake() and plot:GetTerrainType() == GameInfo.Terrains["TERRAIN_COAST"].Index then water = true; what = "OIL"; end
		elseif n <= #land then what = land[n]; n = n + 1; end
		if what then
			ImprovementBuilder.SetImprovementType(plot, -1);
			TerrainBuilder.SetFeatureType(plot, -1);
			ResourceBuilder.SetResourceType(plot, GameInfo.Resources["RESOURCE_" .. what].Index, 1);
			out[#out + 1] = what .. (plot:IsWater() and "(sea)" or "") .. "@" .. plot:GetX() .. "," .. plot:GetY();
		end
	end
end end
return table.concat(out, " ");
