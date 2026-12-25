-- Writes the whole visible state of the game at the start of each human turn, to compare two runs.
function MegaEarthState()
	local turn, out, size = Game.GetCurrentGameTurn(), {}, 0;
	local function flush() if #out > 0 then print("[MegaEarthTest] STATE " .. turn .. " " .. table.concat(out, ";")); out, size = {}, 0; end end
	local function add(s) out[#out + 1] = s; size = size + #s + 1; if size > 900 then flush(); end end
	for i = 0, 63 do
		local p = Players[i];
		if p and p:WasEverAlive() then
			pcall(function() add(string.format("P%d,%d,%d,%d", i, p:GetTreasury():GetGoldBalance() * 10, p:GetTechs():GetNumTechsResearched(), p:GetReligion():GetFaithBalance() * 10)); end);
			for _, u in p:GetUnits():Members() do add(string.format("U%d,%d,%d,%d,%d,%d", i, u:GetID(), u:GetType(), u:GetX(), u:GetY(), u:GetDamage())); end
			for _, c in p:GetCities():Members() do add(string.format("C%d,%d,%d,%d,%d", i, c:GetID(), c:GetX(), c:GetY(), c:GetPopulation())); end
		end
	end
	flush();
end
Events.LocalPlayerTurnBegin.Add(function() local ok, e = pcall(MegaEarthState); if not ok then print("[MegaEarthTest] state: " .. tostring(e)); end end);
return "state";
