-- InGame. Military units of all players together (land, sea and air, not support or civilian), and the turn.
local n, players = 0, 0;
for _, p in ipairs(PlayerManager.GetAliveMajors()) do
	players = players + 1;
	for _, u in p:GetUnits():Members() do
		local f = GameInfo.Units[u:GetType()].FormationClass;
		if f == "FORMATION_CLASS_LAND_COMBAT" or f == "FORMATION_CLASS_NAVAL" or f == "FORMATION_CLASS_AIR" then n = n + 1; end
	end
end
return "turn " .. Game.GetCurrentGameTurn() .. ": " .. n .. " military units of " .. players .. " civilizations, unit costs " .. tostring(GameConfiguration.GetValue("MEGAEARTH_UNIT_COSTS"));
