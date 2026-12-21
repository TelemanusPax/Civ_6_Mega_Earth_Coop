-- Gameplay. For the amenity test: 15 cities for player 0, one improved Silk at the capital, and an
-- Entertainment Complex with an Arena in the capital.
local p = Players[0];
for row in GameInfo.Technologies() do p:GetTechs():SetTech(row.Index, true); end
for row in GameInfo.Civics() do p:GetCulture():SetCivic(row.Index, true); end
local capital = p:GetCities():GetCapitalCity();
local out, made = {}, 0;
for i = 0, Map.GetPlotCount() - 1, 7 do
	if p:GetCities():GetCount() >= 15 then break; end
	local q = Map.GetPlotByIndex(i);
	if q:GetOwner() == -1 and not q:IsWater() and not q:IsMountain() and q:GetUnitCount() == 0
		and Map.GetPlotDistance(q:GetX(), q:GetY(), capital:GetX(), capital:GetY()) < 40 then
		local ok = true;
		for _, c in p:GetCities():Members() do if Map.GetPlotDistance(q:GetX(), q:GetY(), c:GetX(), c:GetY()) < 5 then ok = false; end end
		for pl = 1, 62 do if ok and Players[pl] and Players[pl]:IsAlive() then for _, c in Players[pl]:GetCities():Members() do if Map.GetPlotDistance(q:GetX(), q:GetY(), c:GetX(), c:GetY()) < 5 then ok = false; end end end end
		if ok and p:GetCities():Create(q:GetX(), q:GetY()) then made = made + 1; end
	end
end
out[#out + 1] = "cities " .. p:GetCities():GetCount();
local silk, ec;
for dy = -2, 2 do for dx = -2, 2 do
	local q = Map.GetPlotXYWithRangeCheck(capital:GetX(), capital:GetY(), dx, dy, 1);
	if q and q:GetOwner() == 0 and not q:IsWater() and not q:IsMountain() and q:GetDistrictType() == -1 and q ~= Map.GetPlot(capital:GetX(), capital:GetY()) then
		if not silk then
			silk = q;
			TerrainBuilder.SetFeatureType(q, -1);
			ResourceBuilder.SetResourceType(q, GameInfo.Resources["RESOURCE_SILK"].Index, 1);
			ImprovementBuilder.SetImprovementType(q, GameInfo.Improvements["IMPROVEMENT_PLANTATION"].Index, 0);
		elseif not ec then
			ec = q;
			TerrainBuilder.SetFeatureType(q, -1);
			ImprovementBuilder.SetImprovementType(q, -1);
			ResourceBuilder.SetResourceType(q, -1);
			capital:GetBuildQueue():CreateIncompleteDistrict(GameInfo.Districts["DISTRICT_ENTERTAINMENT_COMPLEX"].Index, q:GetIndex(), 100);
		end
	end
end end
capital:ChangePopulation(10);
local ok = pcall(function() capital:GetBuildQueue():CreateIncompleteBuilding(GameInfo.Buildings["BUILDING_ARENA"].Index, 100); end);
out[#out + 1] = "silk " .. (silk and silk:GetX() .. "," .. silk:GetY() or "none") .. " EC " .. (ec and ec:GetX() .. "," .. ec:GetY() or "none") .. " arena call " .. tostring(ok);
return table.concat(out, " ");
