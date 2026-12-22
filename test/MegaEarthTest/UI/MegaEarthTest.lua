-- Automated test helper: checks the start positions, runs AI autoplay and logs statistics.
include("MegaEarthTestConfig");
include("MegaEarthCommandPoll");

local CONFIG = MegaEarthTestConfig or {};
local m_lastTurnTime = nil;
local m_startTurn = nil;
local m_capitalsReported = false;

function Log( message )
	print("[MegaEarthTest] " .. message);
end

function Try( label, func )
	local ok, result = pcall(func);
	if ok then return result; end
	Log("note: " .. label .. " failed: " .. tostring(result));
	return nil;
end

function GetExpectedStarts()
	local expected = {};
	for row in GameInfo.MapStartPositions() do
		if row.Map == MapConfiguration.GetScript() then expected[row.Value] = row.Plot; end
	end
	return expected;
end

function GetEraName( era )
	local row = era ~= nil and GameInfo.Eras[era];
	return row and row.EraType or tostring(era);
end

-- Where every player's settlers stand on the first turn. In a later era there are several, with
-- more units around them: the nearest settler counts.
function ReportStarts()
	local width, height = Map.GetGridSize();
	local majors = PlayerManager.GetAliveMajorIDs();
	local minors = PlayerManager.GetAliveMinorIDs();
	m_startTurn = Game.GetCurrentGameTurn();
	Log("LOADED turn " .. m_startTurn .. " era " .. (Try("era", function() return GetEraName(Game.GetEras():GetCurrentEra()); end) or "?")
		.. " grid " .. width .. "x" .. height .. " majors " .. #majors .. " minors " .. #minors
		.. " local player " .. tostring(Game.GetLocalPlayer()) .. " multiplayer " .. tostring(GameConfiguration.IsNetworkMultiplayer()));
	local expected = GetExpectedStarts();
	local function Check( ids )
		for _, id in ipairs(ids) do
			local leader = PlayerConfigurations[id]:GetLeaderTypeName();
			local plot = expected[leader];
			local units, settlers, nearest, farthest = 0, 0, nil, 0;
			local x, y = -1, -1;
			for _, unit in Players[id]:GetUnits():Members() do
				units = units + 1;
				local distance = plot and Map.GetPlotDistance(unit:GetX(), unit:GetY(), plot % width, math.floor(plot / width)) or 0;
				farthest = math.max(farthest, distance);
				if x < 0 then x, y = unit:GetX(), unit:GetY(); end
				if GameInfo.Units[unit:GetType()].FoundCity then
					settlers = settlers + 1;
					if nearest == nil or distance < nearest then
						nearest, x, y = distance, unit:GetX(), unit:GetY();
					end
				end
			end
			local status = "NO TSL ROW";
			if units == 0 then
				status = "NO UNITS";
			elseif nearest == nil then
				status = "NO SETTLER";
			elseif plot ~= nil then
				status = (nearest <= 1) and "ok" or ("OFF BY " .. nearest);
			end
			local era = Try("player era", function() return GetEraName(Players[id]:GetEra()); end) or "?";
			Log("START " .. id .. " " .. tostring(leader) .. " at " .. x .. "," .. y .. " " .. status
				.. " (" .. era .. ", units " .. units .. ", settlers " .. settlers .. ", farthest " .. farthest .. ")");
		end
	end
	Check(majors);
	Check(minors);
end

-- Where the capitals were founded, once all players had their first turn.
function ReportCapitals()
	local width = Map.GetGridSize();
	local expected = GetExpectedStarts();
	for _, id in ipairs(PlayerManager.GetAliveMajorIDs()) do
		local leader = PlayerConfigurations[id]:GetLeaderTypeName();
		local plot = expected[leader];
		local capital = Players[id]:GetCities():GetCapitalCity();
		if capital == nil then
			Log("CAPITAL " .. id .. " " .. leader .. " none yet");
		else
			local distance = plot and Map.GetPlotDistance(capital:GetX(), capital:GetY(), plot % width, math.floor(plot / width));
			Log("CAPITAL " .. id .. " " .. leader .. " " .. Locale.Lookup(capital:GetName()) .. " at " .. capital:GetX() .. "," .. capital:GetY()
				.. " " .. (distance and ("distance " .. distance) or "NO TSL ROW") .. ", cities " .. Players[id]:GetCities():GetCount());
		end
	end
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
	local era = Try("era", function() return GetEraName(Game.GetEras():GetCurrentEra()); end) or "?";
	Log("TURN " .. turn .. " (" .. seconds .. "s) " .. era .. " majors " .. #majors .. " minors " .. #PlayerManager.GetAliveMinorIDs()
		.. " cities " .. cities .. " units " .. units .. climate);
	if not m_capitalsReported and m_startTurn ~= nil and turn > m_startTurn then
		m_capitalsReported = true;
		Try("capitals", ReportCapitals);
	end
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
		AutoplayManager.SetReturnAsPlayer(Game.GetLocalPlayer());		-- not always 0: players can swap slots
		AutoplayManager.SetObserveAsPlayer(CONFIG.ObserveAs or Game.GetLocalPlayer());
		AutoplayManager.SetActive(true);
	end
end

function OnLoaded()
	Try("starts", ReportStarts);
	Try("autoplay", StartAutoplay);
end


-- AI experiments (Scripts/MegaEarthExperiment.lua changes the game; this side only watches): every unit an
-- AI major gets, and every turn what each AI major's cities are working on.
if CONFIG.Experiment then
	local loaded = false;
	local function IsAI( id )
		local p = Players[id];
		return p ~= nil and p:IsMajor() and not p:IsHuman();
	end
	Events.LoadGameViewStateDone.Add(function() loaded = true; end);
	Events.UnitAddedToMap.Add(function( playerID, unitID )
		if not loaded or not IsAI(playerID) then return; end
		local unit = Players[playerID]:GetUnits():FindID(unitID);
		if unit == nil then return; end
		local row = GameInfo.Units[unit:GetType()];
		print("[EXP] new turn " .. Game.GetCurrentGameTurn() .. " p" .. playerID .. " " .. row.UnitType
			.. " " .. row.FormationClass .. " level " .. tostring(Try("level", function() return unit:GetExperience():GetLevel(); end)));
	end);
	Events.TurnBegin.Add(function()
		for _, id in ipairs(PlayerManager.GetAliveMajorIDs()) do
			if IsAI(id) then
				Try("queue " .. id, function()
					local counts, names = {}, {};
					for _, city in Players[id]:GetCities():Members() do
						local hash = city:GetBuildQueue():GetCurrentProductionTypeHash();
						local name = "NOTHING";
						if hash ~= 0 then
							local row = GameInfo.Units[hash] or GameInfo.Buildings[hash] or GameInfo.Districts[hash] or GameInfo.Projects[hash];
							name = row and (row.UnitType or row.BuildingType or row.DistrictType or row.ProjectType) or tostring(hash);
						end
						if counts[name] == nil then counts[name] = 0; table.insert(names, name); end
						counts[name] = counts[name] + 1;
					end
					table.sort(names);
					local parts = {};
					for _, name in ipairs(names) do table.insert(parts, name .. "=" .. counts[name]); end
					print("[EXP] queue turn " .. Game.GetCurrentGameTurn() .. " p" .. id .. ": " .. table.concat(parts, " "));
				end);
			end
		end
	end);
end

Events.LoadGameViewStateDone.Add(OnLoaded);
Events.TurnBegin.Add(function() Try("turn", ReportTurn); end);
LuaEvents.AutoPlayEnd.Add(function() Log("AUTOPLAY END"); end);
-- The game loads added screens hidden, and hidden screens get no updates.
ContextPtr:SetHide(false);
ContextPtr:SetUpdate(function( deltaTime ) PollCommand(deltaTime, "InGame"); end);
Log("script loaded");
