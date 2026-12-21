-- InGame. The balance switches as the game has them, and the numbers in its database.
local out = {};
for _, k in ipairs({"MEGAEARTH_UNIT_COSTS", "MEGAEARTH_AMENITIES", "MEGAEARTH_RANGE", "MEGAEARTH_SIGHT", "MEGAEARTH_BUILDERS", "MEGAEARTH_UPKEEP"}) do
	out[#out + 1] = k:sub(11) .. "=" .. tostring(GameConfiguration.GetValue(k));
end
local function unit(name)
	local u, x = GameInfo.Units[name], GameInfo.Units_XP2[name];
	return name:sub(6) .. " " .. tostring(u.StrategicResource):gsub("RESOURCE_", "") .. " " .. (x and x.ResourceCost or 0)
		.. " range " .. u.Range .. " sight " .. u.BaseSightRange;
end
for _, n in ipairs({"UNIT_CROSSBOWMAN", "UNIT_MACHINE_GUN", "UNIT_AT_CREW", "UNIT_DIGGER", "UNIT_WARRIOR", "UNIT_ARCHER", "UNIT_BOMBER"}) do
	out[#out + 1] = unit(n);
end
out[#out + 1] = "silk " .. GameInfo.Resources["RESOURCE_SILK"].Happiness .. " arena " .. GameInfo.Buildings["BUILDING_ARENA"].Entertainment
	.. " EC " .. GameInfo.Districts["DISTRICT_ENTERTAINMENT_COMPLEX"].Entertainment
	.. " engineer " .. GameInfo.Units["UNIT_MILITARY_ENGINEER"].BuildCharges;
return table.concat(out, " | ");
