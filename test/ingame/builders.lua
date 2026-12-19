-- Gameplay. Charges of new units of player 0, and how many improvements one Builder really makes.
local p, out = Players[0], {};
local city = p:GetCities():GetCapitalCity();
local function new(name) return UnitManager.InitUnit(0, name, city:GetX(), city:GetY()); end
for _, name in ipairs({"UNIT_BUILDER", "UNIT_MILITARY_ENGINEER", "UNIT_ARCHAEOLOGIST"}) do
	local u = new(name);
	out[#out + 1] = name .. " " .. (u and (tostring(u:GetBuildCharges()) .. " id " .. u:GetID()) or "none");
end
return table.concat(out, " | ");
