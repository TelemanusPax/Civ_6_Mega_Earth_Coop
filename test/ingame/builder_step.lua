-- Gameplay. Moves a Builder to the next free tile and gives its movement back. Replace ID with the number of the unit.
local p, u = Players[0], nil;
for _, x in p:GetUnits():Members() do if x:GetID() == ID then u = x; end end
if not u or u:GetBuildCharges() == 0 then return "GONE, no charges left"; end
for _, c in p:GetCities():Members() do
	for _, plot in ipairs(c:GetOwnedPlots()) do
		if plot and not plot:IsWater() and not plot:IsMountain() and plot:GetDistrictType() == -1 and plot:GetImprovementType() == -1 and plot:GetResourceType() == -1 and not plot:IsCity() and plot:GetWonderType() == -1 and plot:GetUnitCount() == 0 then
			TerrainBuilder.SetFeatureType(plot, -1);
			TerrainBuilder.SetTerrainType(plot, GameInfo.Terrains["TERRAIN_PLAINS"].Index);
			UnitManager.PlaceUnit(u, plot:GetX(), plot:GetY());
			UnitManager.RestoreMovement(u);
			return u:GetBuildCharges() .. " at " .. plot:GetX() .. "," .. plot:GetY() .. " really " .. u:GetX() .. "," .. u:GetY();
		end
	end
end
return "NO TILE";
