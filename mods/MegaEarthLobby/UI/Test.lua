-- ===========================================================================
--	Mega Earth Co-op: lobby autopilot
--
--	The main menu always loads an empty placeholder screen called "Test", which Firaxis
--	keeps for local experiments. This file takes its place, so none of the game's real
--	menu files have to be replaced.
--
--	The launcher writes a "ticket" (MegaEarthTicket.lua) before it starts the game. The
--	autopilot reads it and then
--	  HOST  opens a lobby with all settings and AI players, or loads a saved game
--	  JOIN  looks for the host's lobby until it finds it, and joins
--	The players only pick a civilization and press Ready. While the lobby is open,
--	MegaEarthLineup.lua keeps all civilizations of the line-up in the game. MegaEarthSetup.lua
--	holds what every game has in common, the ticket holds the choices made in the launcher:
--	  Id, Created      a new id and the time of every start; a ticket is used once
--	  Mode             "HOST", "JOIN" or "NONE"
--	  Room             the name both players entered in the launcher
--	  Zone             matchmaking zone made from the room name. The launcher also writes it to
--	                   the game's LobbyZone option, so that a search only finds this room.
--	  Version          version of the files of this pack; both players need the same one
--	 For HOST:
--	  SavedGame        name of the save to continue. Everything below is then ignored.
--	  Humans           player slots including the host
--	  SameTeam         puts the players in one team
--	  AIDifficulty     for the AI players, who play the rest of the line-up
--	  Options          { option, value } pairs of the game setup
--	  CityStates       another number of city-states than all, for tests
--	 For tests (tools/dev_run.py):
--	  LobbyMode        "STANDARD_LAN" instead of the internet
--	  Mods             ids of further mods
--	  HostLeader, AutoReady
-- ===========================================================================
include("LobbyTypes");
include("PlayerSetupLogic");
include("MegaEarthSetup");
include("MegaEarthLineup");
include("MegaEarthTicket");

local MAX_TICKET_AGE = 10 * 60;		-- seconds; older tickets are left over from an earlier launch
local PARAMETER_SET = "MegaEarth";	-- survives when the menu screens are reloaded
local GAME_NAME = "Mega Earth Co-op";
local LIST_LOBBIES = 0;				-- these two are local to the game's own lobby browser
local SEARCH_INTERNET = 0;
local OTHER_SCREENS = { "Options", "ModsContext", "AdvancedSetup", "ScenarioSetup", "WorldBuilder", "HallofFame",
	"Lobby", "HostGame", "StagingRoom", "LoadGameMenu" };

local m_ticket = MegaEarthTicket or { Mode = "NONE" };
local m_state = nil;
local m_wait = 0;
local m_elapsed = 0;
local m_status = nil;
local m_saveQuery = nil;
local m_attempts = 0;

-- ===========================================================================
function Log( message )
	print("[MegaEarth] " .. message);
end

-- ===========================================================================
--	The status line at the bottom of the main menu. nil hides it.
-- ===========================================================================
function ShowStatus( text, isError )
	if text == m_status then return; end
	m_status = text;
	if text ~= nil then
		Log((isError and "ERROR " or "STATUS ") .. text);
		Controls.StatusText:SetText(isError and ("[COLOR_RED]" .. text .. "[ENDCOLOR]") or text);
		Controls.Status:DoAutoSize();
		Controls.Status:ReprocessAnchoring();
	end
	Controls.Status:SetHide(text == nil);
end

-- ===========================================================================
--	How far this ticket got: nil, "CONNECTING", "LOBBY" or "DONE".
-- ===========================================================================
function GetPhase()
	if Automation.GetSetParameter(PARAMETER_SET, "TicketId") ~= m_ticket.Id then return nil; end
	return Automation.GetSetParameter(PARAMETER_SET, "Phase");
end

function SetPhase( phase )
	Automation.SetSetParameter(PARAMETER_SET, "TicketId", m_ticket.Id);
	Automation.SetSetParameter(PARAMETER_SET, "Phase", phase);
end

-- ===========================================================================
--	Go to a new step after a delay (in seconds). GoTo(nil) stops the autopilot.
-- ===========================================================================
function GoTo( step, delay )
	m_state = step;
	m_wait = delay or 0;
	m_elapsed = 0;
end

function OnUpdate( deltaTime )
	if m_state == nil then return; end
	if m_wait > 0 then
		m_wait = m_wait - deltaTime;
		return;
	end
	m_elapsed = m_elapsed + deltaTime;
	local ok, err = pcall(m_state);
	if not ok then
		GoTo(nil);
		ShowStatus("The Mega Earth lobby script failed: " .. tostring(err), true);
	end
end

-- The other screens are children of the main menu, so the menu itself is never hidden behind them.
function IsScreenOpen( path )
	local screen = ContextPtr:LookUpControl("/FrontEnd/" .. path);
	return screen ~= nil and not screen:IsHidden();
end

function IsAtMainMenu()
	if not IsScreenOpen("MainMenu") or IsScreenOpen("JoiningRoom") then return false; end
	for _, name in ipairs(OTHER_SCREENS) do
		if IsScreenOpen("MainMenu/" .. name) then return false; end
	end
	return true;
end

function GetLobbyMode()
	return m_ticket.LobbyMode or MPLobbyTypes.STANDARD_INTERNET;
end

-- ===========================================================================
--	Step: wait for the main menu and for Steam
-- ===========================================================================
function Step_WaitForMenu()
	if IsAtMainMenu() then
		Log("Main menu is up, mode " .. m_ticket.Mode);
		GoTo(Step_WaitForSteam, 1);
	end
end

function Step_WaitForSteam()
	if Network.IsInternetLobbyServiceAvailable() then
		if m_ticket.Mode == "JOIN" then
			GoTo(Step_Join);
		elseif m_ticket.SavedGame ~= nil then
			GoTo(Step_FindSavedGame);
		else
			ShowStatus("Setting up the game ...");
			GoTo(Step_Host, 0.5);
		end
	elseif m_elapsed < 20 then
		ShowStatus("Waiting for Steam ...");
	else
		-- Keeps waiting: as soon as Steam is back, the autopilot goes on.
		ShowStatus("The game has no connection to Steam. Check that Steam is running, online and logged in.", true);
	end
end

-- ===========================================================================
--	Game setup helpers. These go through the same parameter logic as the Create Game screen,
--	so every dependency between options is respected.
-- ===========================================================================
function FindValue( parameter, value )
	for _, candidate in ipairs(parameter.Values) do
		if tostring(candidate.Value) == tostring(value) then
			return candidate;
		end
	end
	return nil;
end

function SetGameOption( id, value )
	local parameter = g_GameParameters.Parameters[id];
	if parameter == nil then
		Log("ERROR Option " .. id .. " does not exist");
		return;
	end
	if parameter.Values ~= nil and parameter.Values.Type ~= "IntRange" then
		local found = FindValue(parameter, value);
		if found == nil then
			Log("ERROR Option " .. id .. " has no value " .. tostring(value));
			return;
		end
		value = found;
	end
	g_GameParameters:SetParameterValue(parameter, value);
	GameSetup_RefreshParameters();
end

function SetPlayerOption( playerID, id, value )
	local parameters = GetPlayerParameters(playerID);
	local parameter = parameters and parameters.Parameters[id];
	local found = parameter and FindValue(parameter, value);
	if found == nil then
		Log("ERROR Slot " .. playerID .. " has no " .. id .. " " .. tostring(value));
		return;
	end
	parameters:SetParameterValue(parameter, found);
end

function DescribeOption( id )
	local parameter = g_GameParameters.Parameters[id];
	if parameter == nil then return id .. " = <none>"; end
	local value = parameter.Value;
	if type(value) == "table" then value = value.Value; end
	return id .. " = " .. tostring(value);
end

-- ===========================================================================
--	Uses the official content plus our own mods. This applies to this game only: the
--	player's mod list in the Additional Content screen is left alone.
-- ===========================================================================
function SelectMods()
	local wanted = {};
	for _, list in ipairs({ MegaEarthSetup.Mods, m_ticket.Mods or {} }) do
		for _, id in ipairs(list) do
			wanted[string.lower(id)] = true;
		end
	end
	GameConfiguration.ClearEnabledMods();
	for _, mod in ipairs(Modding.GetInstalledMods()) do
		local id = string.lower(mod.Id);
		if wanted[id] then
			wanted[id] = nil;
			GameConfiguration.AddEnabledMods(mod.Id);
		elseif mod.Official and mod.Enabled then
			GameConfiguration.AddEnabledMods(mod.Id);
		end
	end
	for id in pairs(wanted) do
		Log("ERROR Mod is not installed: " .. id);
	end
	LogEnabledMods();
end

function LogEnabledMods()
	local count = 0;
	for _, mod in ipairs(GameConfiguration.GetEnabledMods() or {}) do
		count = count + 1;
		if not mod.Official then
			Log("  mod " .. tostring(mod.Id) .. " " .. tostring(mod.Title or mod.Name));
		end
	end
	Log("Enabled for this game: " .. count .. " mods including official content");
end

-- ===========================================================================
--	Step: create the lobby for a new game
-- ===========================================================================
function Step_Host()
	GoTo(nil);
	local lobbyMode = GetLobbyMode();
	Log("Hosting, lobby " .. lobbyMode);
	LuaEvents.ChangeMPLobbyMode(lobbyMode);

	GameConfiguration.SetToDefaults(GameModeTypeForMPLobbyType(lobbyMode));
	GameConfiguration.RegenerateSeeds();
	SelectMods();
	GameConfiguration.SetRuleSet(MegaEarthSetup.Ruleset);
	GameConfiguration.SetValue("GAME_NAME", GetGameName());

	BuildHeadlessGameSetup();
	RebuildPlayerParameters(true);
	GameSetup_RefreshParameters();

	local cityStates = { { "CityStateCount", m_ticket.CityStates or MegaEarthSetup.CityStates } };
	for _, options in ipairs({ MegaEarthSetup.Options, m_ticket.Options or {}, cityStates }) do
		for _, option in ipairs(options) do
			SetGameOption(option[1], option[2]);
		end
		for _, option in ipairs(options) do
			Log("  " .. DescribeOption(option[1]));
		end
	end

	SetupPlayers();

	ReleasePlayerParameters();
	HideGameSetup();

	SetPhase("CONNECTING");
	Network.HostGame(ServerTypeForMPLobbyType(lobbyMode));
	GoTo(Step_WaitForLobby, 0.5);
end

function GetGameName()
	return GAME_NAME .. " " .. (m_ticket.Version or "") .. " [" .. (m_ticket.Room or "") .. "]";
end

-- ===========================================================================
--	One slot for the host, open slots for friends, and AI players for the rest of the line-up.
--	The first leaders of the line-up stay free: the players get them in the lobby.
-- ===========================================================================
function SetupPlayers()
	local humans = m_ticket.Humans or 2;
	local maximum = MapConfiguration.GetMaxMajorPlayers();
	local lineup = GetLineup(0);		-- before the lobby is open, every leader counts as owned
	local total = math.min(math.max(#lineup, humans), maximum);

	GameConfiguration.SetParticipatingPlayerCount(total + GameConfiguration.GetHiddenPlayerCount());
	for playerID = 0, total - 1 do
		local status = SlotStatus.SS_COMPUTER;
		if playerID == 0 then
			status = SlotStatus.SS_TAKEN;
		elseif playerID < humans then
			status = SlotStatus.SS_OPEN;
		end
		PlayerConfigurations[playerID]:SetSlotStatus(status);
	end
	RebuildPlayerParameters(true);
	GameSetup_RefreshParameters();

	for playerID = humans, total - 1 do
		SetPlayerOption(playerID, "PlayerLeader", lineup[playerID + 1]);
		if m_ticket.AIDifficulty ~= nil then
			SetPlayerOption(playerID, "PlayerDifficulty", m_ticket.AIDifficulty);
		end
	end
	Log("Players: " .. humans .. " human, " .. (total - humans) .. " AI, line-up of " .. #lineup .. ", the map allows " .. maximum);
end

-- ===========================================================================
--	Step: continue a saved game. The save brings its own settings, mods and players.
-- ===========================================================================
function Step_FindSavedGame()
	ShowStatus("Loading the saved game \"" .. m_ticket.SavedGame .. "\" ...");
	LuaEvents.ChangeMPLobbyMode(GetLobbyMode());
	GameConfiguration.SetToDefaults(GameModeTypeForMPLobbyType(GetLobbyMode()));
	local options = SaveLocationOptions.NORMAL + SaveLocationOptions.AUTOSAVE + SaveLocationOptions.QUICKSAVE + SaveLocationOptions.LOAD_METADATA;
	m_saveQuery = UI.QuerySaveGameList(SaveLocations.LOCAL_STORAGE, SaveTypes.NETWORK_MULTIPLAYER, options, SaveFileTypes.GAME_STATE);
	GoTo(Step_WaitForSavedGame);
end

function Step_WaitForSavedGame()
	if m_elapsed > 60 then
		ShowStatus("The game did not list its saved games. Load the game by hand: Multiplayer, Internet, Load Game.", true);
		GoTo(nil);
	end
end

function OnFileListQueryResults( files, queryID )
	if m_saveQuery == nil or queryID ~= m_saveQuery then return; end
	UI.CloseFileListQuery(m_saveQuery);
	m_saveQuery = nil;
	for _, file in ipairs(files or {}) do
		if not file.IsDirectory and string.lower(Path.GetFileNameWithoutExtension(file.Name)) == string.lower(m_ticket.SavedGame) then
			Log("Found " .. file.Name .. ", turn " .. tostring(file.CurrentTurn) .. ", " .. tostring(file.DisplaySaveTime));
			SetPhase("CONNECTING");
			Network.LeaveGame();
			Network.LoadGame(file, ServerTypeForMPLobbyType(GetLobbyMode()));
			GoTo(Step_WaitForLobby, 0.5);
			return;
		end
	end
	ShowStatus("The saved game \"" .. m_ticket.SavedGame .. "\" was not found.", true);
	GoTo(nil);
end

-- ===========================================================================
--	Step: find the friend's lobby and join it
-- ===========================================================================
function Step_Join()
	LuaEvents.ChangeMPLobbyMode(GetLobbyMode());
	Matchmaking.InitLobby(LobbyTypeForMPLobbyType(GetLobbyMode()));
	Matchmaking.SetGameListType(LIST_LOBBIES, SEARCH_INTERNET);
	GoTo(Step_Search);
end

function Step_Search()
	if Network.IsInSession() then
		GoTo(Step_WaitForLobby);		-- joined in another way, for example with a Steam invitation
	elseif IsAtMainMenu() then
		ShowStatus("Looking for your friend's game in room \"" .. tostring(m_ticket.Room) .. "\" ...");
		Matchmaking.RefreshGameList();
		GoTo(Step_ReadSearchResults, 2);
	end
end

function Step_ReadSearchResults()
	if Matchmaking.IsRefreshingGameList() and m_elapsed < 15 then return; end
	local game = FindRoom(Matchmaking.GetGameList() or {});
	if game == nil then
		GoTo(Step_Search, 3);
	elseif game.GameVersion ~= UI.GetNetworkVersion() then
		ShowStatus("Found the room, but your friend's game is version " .. tostring(game.GameVersion) .. " and yours is "
			.. UI.GetNetworkVersion() .. ". Update the older one in Steam.", true);
		GoTo(nil);
	elseif not IsSamePackVersion(game) then
		ShowStatus("Found the room, but you and your friend have different versions of Mega Earth Co-op. "
			.. "Close the game on both PCs and start it again with the launcher.", true);
		GoTo(nil);
	else
		m_attempts = m_attempts + 1;
		ShowStatus("Found \"" .. tostring(game.serverName) .. "\", joining ...");
		SetPhase("CONNECTING");
		local started = Network.JoinGame(game.serverID);
		Log("Join attempt " .. m_attempts .. ", server " .. tostring(game.serverID) .. ", started " .. tostring(started));
		GoTo(Step_WaitForLobby, 0.5);
	end
end

-- In our own matchmaking zone every lobby is ours. Without it, only the name counts.
function FindRoom( games )
	local isOwnZone = m_ticket.Zone ~= nil and tostring(Options.GetUserOption("Multiplayer", "LobbyZone")) == tostring(m_ticket.Zone);
	local room = string.lower("[" .. tostring(m_ticket.Room) .. "]");
	for _, game in ipairs(games) do
		local isReady = game.Initialized ~= nil and game.Initialized ~= FireWireTypes.FIREWIRE_INVALID_ID;
		local name = string.lower(tostring(game.serverName));
		if isReady and (isOwnZone or string.find(name, room, 1, true) ~= nil) then
			return game;
		end
	end
	return nil;
end

-- A saved game keeps the name, and so the version, it was started with.
function IsSamePackVersion( game )
	local version = string.match(tostring(game.serverName), "^" .. GAME_NAME:gsub("%-", "%%-") .. " (%S+) %[");
	return game.SavedGame or version == nil or m_ticket.Version == nil or version == m_ticket.Version;
end

-- ===========================================================================
--	Step: wait for the lobby, then look after it until the game starts
-- ===========================================================================
function Step_WaitForLobby()
	if Network.IsInSession() and Network.GetLocalPlayerID() >= 0 and IsScreenOpen("MainMenu/StagingRoom") then
		GoTo(Step_LobbyOpened, 3);
	elseif m_elapsed > 120 or (m_elapsed > 10 and not Network.IsInSession() and IsAtMainMenu()) then
		if m_ticket.Mode == "JOIN" and m_attempts < 5 then
			Log("Joining did not work, trying again");
			GoTo(Step_Search, 5);
		else
			ShowStatus("The lobby could not be opened. Close the game and start it again with the launcher.", true);
			SetPhase("DONE");
			GoTo(nil);
		end
	end
end

function Step_LobbyOpened()
	SetPhase("LOBBY");
	ShowStatus(nil);
	local map = MapConfiguration.GetScript();
	Log("LOBBY OPEN as " .. (Network.IsGameHost() and "host" or "guest") .. ", slot " .. Network.GetLocalPlayerID() .. ", "
		.. #GetSlots(SlotStatus.SS_TAKEN) .. " human, " .. #GetSlots(SlotStatus.SS_OPEN) .. " open, "
		.. #GetSlots(SlotStatus.SS_COMPUTER) .. " AI, map " .. tostring(map)
		.. ", saved game " .. tostring(GameConfiguration.GetGameState() ~= GameStateTypes.GAMESTATE_PREGAME));
	LogOwnedLeaders();
	if m_ticket.HostLeader ~= nil and IsOwned(Network.GetLocalPlayerID(), m_ticket.HostLeader) then
		SetLeaderInLobby(Network.GetLocalPlayerID(), m_ticket.HostLeader);
	end
	if m_ticket.AutoReady then
		GoTo(Step_PressReady, 3);
	else
		GoTo(Step_KeepLobby);
	end
end

function Step_KeepLobby()
	if Network.IsInSession() then
		KeepLineup(m_ticket);
		GoTo(Step_KeepLobby, 0.5);
	else
		Log("Left the lobby");
		SetPhase("DONE");
		GoTo(nil);
	end
end

function Step_PressReady()
	KeepLineup(m_ticket);
	Log("Pressing Ready");
	PlayerConfigurations[Network.GetLocalPlayerID()]:SetReady(true);
	Network.BroadcastPlayerInfo();
	GoTo(Step_KeepLobby, 0.5);
end

-- ===========================================================================
function Initialize()
	if m_ticket.Mode == nil or m_ticket.Mode == "NONE" then
		return;
	end
	local age = os.time() - (m_ticket.Created or 0);
	local phase = GetPhase();
	Log("Ticket " .. tostring(m_ticket.Id) .. ", mode " .. m_ticket.Mode .. ", age " .. age .. "s, phase " .. tostring(phase));
	if phase == nil and age < MAX_TICKET_AGE then
		GoTo(Step_WaitForMenu, 1);
	elseif phase == "CONNECTING" or (phase == "LOBBY" and Network.IsInSession()) then
		GoTo(Step_WaitForLobby, 1);		-- the menu screens were reloaded on the way into the lobby
	else
		return;
	end
	LuaEvents.FileListQueryResults.Add(OnFileListQueryResults);
	ContextPtr:SetShutdown(OnShutdown);
	ContextPtr:SetUpdate(OnUpdate);
end

function OnShutdown()
	LuaEvents.FileListQueryResults.Remove(OnFileListQueryResults);
end
Initialize();
