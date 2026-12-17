-- Automated test helper: checks the start positions, runs AI autoplay and logs statistics.
include("MegaEarthTestConfig");
include("MegaEarthCommandPoll");

local CONFIG = MegaEarthTestConfig or {};
local m_lastTurnTime = nil;

function Log( message )
	print("[MegaEarthTest] " .. message);
end

function Try( label, func )
	local ok, result = pcall(func);
	if ok then return result; end
	Log("note: " .. label .. " failed: " .. tostring(result));
	return nil;
end

function ReportStarts()
	local width, height = Map.GetGridSize();
	local majors = PlayerManager.GetAliveMajorIDs();
	local minors = PlayerManager.GetAliveMinorIDs();
	Log("LOADED turn " .. Game.GetCurrentGameTurn() .. " grid " .. width .. "x" .. height .. " majors " .. #majors .. " minors " .. #minors
		.. " local player " .. tostring(Game.GetLocalPlayer()) .. " multiplayer " .. tostring(GameConfiguration.IsNetworkMultiplayer()));

	local expected = {};
	for row in GameInfo.MapStartPositions() do
		if row.Map == MapConfiguration.GetScript() then expected[row.Value] = row.Plot; end
	end
	local function Check( ids )
		for _, id in ipairs(ids) do
			local leader = PlayerConfigurations[id]:GetLeaderTypeName();
			local x, y = -1, -1;
			for _, unit in Players[id]:GetUnits():Members() do
				x, y = unit:GetX(), unit:GetY();
				break;
			end
			local plot = expected[leader];
			local status = "NO TSL ROW";
			if plot ~= nil and x >= 0 then
				local distance = Map.GetPlotDistance(x, y, plot % width, math.floor(plot / width));
				status = (distance <= 1) and "ok" or ("OFF BY " .. distance);
			elseif x < 0 then
				status = "NO UNITS";
			end
			Log("START " .. id .. " " .. tostring(leader) .. " at " .. x .. "," .. y .. " " .. status);
		end
	end
	Check(majors);
	Check(minors);
end

function ReportTurn()
	local now = os.time();
	local turn = Game.GetCurrentGameTurn();
	local seconds = m_lastTurnTime and (now - m_lastTurnTime) or 0;
	m_lastTurnTime = now;
	local majors = PlayerManager.GetAliveMajorIDs();
	local cities, units, wars = 0, 0, 0;
	for _, id in ipairs(majors) do
		cities = cities + Players[id]:GetCities():GetCount();
		units = units + Players[id]:GetUnits():GetCount();
	end
	local climate = Try("climate", function()
		return " temp " .. string.format("%.2f", GameClimate.GetTemperatureChange()) .. " climate level " .. tostring(GameClimate.GetClimateChangeLevel())
			.. " flooded " .. tostring(GameClimate.GetTilesFlooded()) .. " submerged " .. tostring(GameClimate.GetTilesSubmerged());
	end) or "";
	local era = Try("era", function() return GameInfo.Eras[Game.GetEras():GetCurrentEra()].EraType; end) or "?";
	Log("TURN " .. turn .. " (" .. seconds .. "s) " .. era .. " majors " .. #majors .. " minors " .. #PlayerManager.GetAliveMinorIDs()
		.. " cities " .. cities .. " units " .. units .. climate);
	if turn % 10 == 0 then
		for _, id in ipairs(majors) do
			Try("player " .. id, function()
				local player = Players[id];
				local stats = player:GetStats();
				Log("PLAYER " .. turn .. " " .. id .. " " .. PlayerConfigurations[id]:GetLeaderTypeName()
					.. " cities " .. player:GetCities():GetCount() .. " units " .. player:GetUnits():GetCount()
					.. " techs " .. stats:GetNumTechsResearched() .. " civics " .. stats:GetNumCivicsCompleted()
					.. " score " .. player:GetScore() .. " gold " .. math.floor(player:GetTreasury():GetGoldBalance())
					);
			end);
		end
	end
end

function StartAutoplay()
	local turns = CONFIG.AutoplayTurns or 0;
	if turns > 0 then
		Log("Autoplay for " .. turns .. " turns");
		AutoplayManager.SetTurns(turns);
		AutoplayManager.SetReturnAsPlayer(0);
		AutoplayManager.SetObserveAsPlayer(CONFIG.ObserveAs or 0);
		AutoplayManager.SetActive(true);
	end
end

function OnLoaded()
	Try("starts", ReportStarts);
	Try("autoplay", StartAutoplay);
end

Events.LoadGameViewStateDone.Add(OnLoaded);
Events.TurnBegin.Add(function() Try("turn", ReportTurn); end);
LuaEvents.AutoPlayEnd.Add(function() Log("AUTOPLAY END"); end);
-- The game loads added screens hidden, and hidden screens get no updates.
ContextPtr:SetHide(false);
ContextPtr:SetUpdate(function( deltaTime ) PollCommand(deltaTime, "InGame"); end);
Log("script loaded");
