-- Gameplay. Gives player 0 the 7 tiles around a place far from its units and cities, then takes them away again.
-- Output: how many tiles 2 and 3 steps from the centre (1 and 2 past the new border) player 0 sees before, with
-- the land and after, and whether every visibility count is back as it was.
local v = PlayersVisibility[0];
local p0 = Players[0];
local city = p0:GetCities():GetCapitalCity();
local function far(plot)
	for _, u in p0:GetUnits():Members() do if Map.GetPlotDistance(u:GetX(), u:GetY(), plot:GetX(), plot:GetY()) < 12 then return false; end end
	for _, c in p0:GetCities():Members() do if Map.GetPlotDistance(c:GetX(), c:GetY(), plot:GetX(), plot:GetY()) < 12 then return false; end end
	return true;
end
local centre;
for i = 0, Map.GetPlotCount() - 1, 97 do
	local q = Map.GetPlotByIndex(i);
	if q:GetOwner() == -1 and not q:IsWater() and q:GetY() > 10 and q:GetY() < Map.GetGridSize() and far(q) then
		local free = true;
		for dx = -1, 1 do for dy = -1, 1 do local r = Map.GetPlotXYWithRangeCheck(q:GetX(), q:GetY(), dx, dy, 1); if r and r:GetOwner() ~= -1 then free = false; end end end
		if free then centre = q; break; end
	end
end
local rings = {};
for dx = -4, 4 do for dy = -4, 4 do
	local r = Map.GetPlotXYWithRangeCheck(centre:GetX(), centre:GetY(), dx, dy, 4);
	if r then table.insert(rings, {r, Map.GetPlotDistance(centre:GetX(), centre:GetY(), r:GetX(), r:GetY())}); end
end end
local function count(label)
	local seen = {[0] = 0, 0, 0, 0, 0};
	for _, t in ipairs(rings) do if v:IsVisible(t[1]:GetIndex()) then seen[t[2]] = seen[t[2]] + 1; end end
	return label .. " " .. seen[0] .. "/" .. seen[1] .. "/" .. seen[2] .. "/" .. seen[3] .. "/" .. seen[4];
end
local function counts() local c = {}; for k, t in ipairs(rings) do c[k] = v:GetVisibilityCount(t[1]:GetIndex()); end return c; end
local out = { "centre " .. centre:GetX() .. "," .. centre:GetY() .. " seen at distance 0/1/2/3/4:" };
local before = counts();
out[#out + 1] = count("before");
for _, t in ipairs(rings) do if t[2] <= 1 then t[1]:SetOwner(0, city:GetID(), true); end end
out[#out + 1] = count("owned");
for _, t in ipairs(rings) do if t[2] <= 1 then t[1]:SetOwner(-1, -1, true); end end
out[#out + 1] = count("given up");
local after, same = counts(), true;
for k in ipairs(rings) do if after[k] ~= before[k] then same = false; end end
out[#out + 1] = "counts back as before: " .. tostring(same);
return table.concat(out, " ");
