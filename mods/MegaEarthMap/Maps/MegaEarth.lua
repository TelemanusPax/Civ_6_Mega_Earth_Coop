-- Runs once when a new game starts on this map.
include "MapUtilities"

function InitializeNewGame()
	local width, height = Map.GetGridSize();
	AddGoodies(width, height);	-- tribal villages
	AddLeyLines();			-- only does anything in Secret Societies games
end

LuaEvents.NewGameInitialized.Add(InitializeNewGame);
