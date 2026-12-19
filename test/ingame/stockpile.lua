-- InGame. Strategic resources of player 0: stock, and what comes in per turn.
local r, out = Players[0]:GetResources(), { "turn " .. Game.GetCurrentGameTurn() };
for _, n in ipairs({"HORSES", "IRON", "NITER", "COAL", "ALUMINUM", "OIL", "URANIUM"}) do
	local i = GameInfo.Resources["RESOURCE_" .. n].Index;
	out[#out + 1] = n .. " " .. r:GetResourceAmount(i) .. " +" .. r:GetResourceAccumulationPerTurn(i);
end
return table.concat(out, " | ");
