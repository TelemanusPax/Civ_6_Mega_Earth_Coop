-- InGame. Player 0 tries to buy UNIT (replaced by the caller) with gold in its capital, as the city screen does.
-- Output: whether the game allows it (and why not), the stock of the unit's resource and the number of units.
-- Run test/ingame/units_cost_set.lua in Gameplay first for gold and the amount of the resource; read the
-- result with this file again after a second (the purchase goes through the game's messages).
local p = Players[0];
local city = p:GetCities():GetCapitalCity();
local u = GameInfo.Units["UNIT"];
local r = GameInfo.Resources[u.StrategicResource];
local why = "";
local params = {};
params[CityCommandTypes.PARAM_UNIT_TYPE] = u.Hash;
params[CityCommandTypes.PARAM_MILITARY_FORMATION_TYPE] = MilitaryFormationTypes.STANDARD_MILITARY_FORMATION;
params[CityCommandTypes.PARAM_YIELD_TYPE] = GameInfo.Yields["YIELD_GOLD"].Index;
local ok, results = CityManager.CanStartCommand(city, CityCommandTypes.PURCHASE, false, params, true);
if not ok and results and results[CityCommandResults.FAILURE_REASONS] then
	for _, t in ipairs(results[CityCommandResults.FAILURE_REASONS]) do why = why .. Locale.Lookup(t) .. " "; end
end
local stock = p:GetResources():GetResourceAmount(r.Index);
if ok and "BUY" == "BUY" then CityManager.RequestCommand(city, CityCommandTypes.PURCHASE, params); end
return u.UnitType:sub(6) .. " can buy " .. tostring(ok) .. " " .. why .. "| " .. r.ResourceType:sub(10) .. " " .. stock .. " | units " .. p:GetUnits():GetCount();
