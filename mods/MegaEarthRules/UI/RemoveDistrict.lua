-- Takes a district away when its "Remove ..." project is finished.
--
-- Screens run only on their own PC, so this never changes the game itself. It sends a player
-- command, like every button in the game does, and Scripts/RemoveDistrictGameplay.lua carries it out on
-- all PCs at the same moment. That keeps multiplayer games in step.

local projects = {};	-- project index -> true
for row in GameInfo.MegaEarthRemovableDistricts() do
	local project = GameInfo.Projects[row.ProjectType];
	if project then
		projects[project.Index] = true;
	end
end

local function OnCityProjectCompleted(playerID, cityID, projectIndex, buildingIndex, x, y, isCanceled)
	if playerID ~= Game.GetLocalPlayer() or isCanceled or not projects[projectIndex] then
		return;
	end
	UI.RequestPlayerOperation(playerID, PlayerOperations.EXECUTE_SCRIPT, {
		OnStart = "MegaEarthRemoveDistrict",
		CityID = cityID,
		ProjectIndex = projectIndex,
	});
end

Events.CityProjectCompleted.Add(OnCityProjectCompleted);
