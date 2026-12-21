-- InGame. The tooltip text the production list and the tech tree show for some units (the game's own
-- ToolTipHelper, with Gathering Storm's resource lines), cut to the lines about cost and resources.
include("ToolTipHelper");
include("ToolTipHelper_PlayerYields");
local q = Players[0]:GetCities():GetCapitalCity():GetBuildQueue();
local out = {};
for _, n in ipairs({"UNIT_MACHINE_GUN", "UNIT_AT_CREW", "UNIT_CROSSBOWMAN", "UNIT_INFANTRY", "UNIT_WARRIOR"}) do
	local u = GameInfo.Units[n];
	local text = ToolTipHelper.GetUnitToolTip(u.Hash, MilitaryFormationTypes.STANDARD_MILITARY_FORMATION, q);
	local keep = {};
	for line in ((text or ""):gsub("%[NEWLINE%]", "\n")):gmatch("[^\n]+") do
		if line:find("RESOURCE") or line:find("Cost") or line:find("Maintenance") or line:find("Requires") then keep[#keep + 1] = line; end
	end
	out[#out + 1] = n:sub(6) .. ": " .. table.concat(keep, " / ");
end
return table.concat(out, " || ");
