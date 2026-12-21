-- Gameplay. New units of player 0: range, sight and charges as the game works them out.
local city = Players[0]:GetCities():GetCapitalCity();
local out = {};
for _, name in ipairs({"UNIT_ARCHER", "UNIT_CROSSBOWMAN", "UNIT_ARTILLERY", "UNIT_BATTLESHIP", "UNIT_WARRIOR", "UNIT_BUILDER", "UNIT_MILITARY_ENGINEER"}) do
	local u = UnitManager.InitUnit(0, name, city:GetX(), city:GetY());
	if u then
		out[#out + 1] = name:sub(6) .. " range " .. u:GetRange() .. " charges " .. u:GetBuildCharges();
		UnitManager.Kill(u, false);
	end
end
return table.concat(out, " | ");
