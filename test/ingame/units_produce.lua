-- InGame. Whether a city may build UNIT (replaced by the caller), as the production list decides it, for player 0
-- and for one AI player, and the reason the game gives when not. Run units_cost_set.lua (Gameplay, for player
-- 0) and set the AI's stock the same way first. Output per player: may build, reason, resource stock.
local u = GameInfo.Units["UNIT"];
local r = GameInfo.Resources[u.StrategicResource or "RESOURCE_IRON"]; -- a unit without one shows the iron stock
local out = { u.UnitType:sub(6) .. " needs " .. (GameInfo.Units_XP2[u.UnitType] and GameInfo.Units_XP2[u.UnitType].ResourceCost or 0) .. " " .. r.ResourceType:sub(10) };
for _, pl in ipairs({0, PLAYER}) do
	local city = Players[pl]:GetCities():GetCapitalCity();
	local params = {};
	params[CityOperationTypes.PARAM_UNIT_TYPE] = u.Hash;
	local ok, results = CityManager.CanStartOperation(city, CityOperationTypes.BUILD, params, true);
	local why = "";
	if results and results[CityOperationResults.FAILURE_REASONS] then
		for _, t in ipairs(results[CityOperationResults.FAILURE_REASONS]) do why = why .. Locale.Lookup(t) .. " "; end
	end
	out[#out + 1] = "player " .. pl .. " may build " .. tostring(ok) .. " " .. why .. "(stock " .. Players[pl]:GetResources():GetResourceAmount(r.Index) .. ")";
end
return table.concat(out, " | ");
