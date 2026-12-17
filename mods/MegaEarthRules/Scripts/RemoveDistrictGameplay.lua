-- Carries out the command sent by UI/RemoveDistrict.lua, on every PC in the game.

-- The removal projects and the district each one takes away. The table is keyed by district type.
local m_districtOfProject = {};	-- project type -> district type
for row in GameInfo.MegaEarthRemovableDistricts() do
	m_districtOfProject[row.ProjectType] = row.DistrictType;
end

-- The type of the city's finished district of this kind: the normal one or the civilization's own
-- version of it. Gameplay scripts cannot go through a city's districts with Members() as screens can,
-- only by number, and they remove a district by its type.
local function FindDistrictType(city, districtType)
	local wanted = { [districtType] = true };
	for row in GameInfo.DistrictReplaces() do
		if row.ReplacesDistrictType == districtType then
			wanted[row.CivUniqueDistrictType] = true;
		end
	end
	local districts = city:GetDistricts();
	for i = 0, districts:GetNumDistricts() - 1 do
		local district = districts:GetDistrictByIndex(i);
		local info = district and GameInfo.Districts[district:GetType()];
		if info and wanted[info.DistrictType] and district:IsComplete() then
			return district:GetType(), info.DistrictType;
		end
	end
end

local function OnRemoveDistrict(playerID, parameters)
	local player = Players[playerID];
	local city = player and player:GetCities():FindID(parameters.CityID);
	local project = GameInfo.Projects[parameters.ProjectIndex];
	local removable = project and m_districtOfProject[project.ProjectType];
	if not city or not removable then
		return;
	end
	local districtType, name = FindDistrictType(city, removable);
	if districtType then
		city:GetDistricts():RemoveDistrict(districtType);
		print("[MegaEarth] Player " .. playerID .. " removed " .. name .. " from city " .. parameters.CityID);
	end
end

GameEvents.MegaEarthRemoveDistrict.Add(OnRemoveDistrict);
