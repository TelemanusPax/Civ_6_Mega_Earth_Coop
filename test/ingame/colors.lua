-- InGame. Every player's colors: none may be invisible, no two main colors the same.
local seen, out, bad = {}, {}, 0;
for i = 0, 63 do
	local c = PlayerConfigurations[i];
	if c and c:GetLeaderTypeName() and Players[i] and Players[i]:IsAlive() ~= nil then
		local p, s = UI.GetPlayerColors(i);
		if (p or 0) == 0 or (s or 0) == 0 or seen[p] then bad = bad + 1; out[#out + 1] = "BAD " .. i .. " " .. c:GetLeaderTypeName(); end
		seen[p] = true;
	end
end
local n = 0; for _ in pairs(seen) do n = n + 1; end
return n .. " players with colors, " .. bad .. " invisible or the same " .. table.concat(out, " ");
