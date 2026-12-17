-- ===========================================================================
--	Mega Earth Co-op: who plays whom
--
--	The AI line-up is a priority list (MegaEarthSetup.lua). The game refuses to start when the
--	host does not own an AI player's leader, and nobody should have to share a civilization with
--	the AI. So while the lobby is open, KeepLineup looks at all slots twice a second:
--	  - an AI whose leader is random or not owned gets the next free leader of the list
--	  - an AI whose civilization is picked by a player moves aside, and moves back when the
--	    player changes their mind
--	  - a player who is still "Random" gets one of the leaders they own
--	  - the friend's empty slot blocks the start, so the host cannot start alone by accident
-- ===========================================================================
local PLAYER_DOMAIN = "Players:Expansion2_Players";
local TEAM_OF_THE_PLAYERS = 0;

local m_leaders = nil;			-- leader type -> { Civilization, Name }
local m_movedAside = {};		-- AI slot -> { From, To }
local m_teamChosen = false;
local m_slotsOpened = false;

-- ===========================================================================
function GetLeaders()
	if m_leaders == nil then
		m_leaders = {};
		local rows = DB.ConfigurationQuery("SELECT LeaderType, LeaderName, CivilizationType FROM Players WHERE Domain = ?", PLAYER_DOMAIN);
		for _, row in ipairs(rows or {}) do
			m_leaders[row.LeaderType] = { Civilization = row.CivilizationType, Name = row.LeaderName };
		end
	end
	return m_leaders;
end

function GetCivilization( leaderType )
	local leader = GetLeaders()[leaderType];
	return leader and leader.Civilization;
end

-- The game only knows which leaders are owned once the lobby is open. Before that it says yes to all.
function IsOwned( playerID, leaderType )
	return GetCivilization(leaderType) ~= nil and Modding.IsLeaderAllowed(playerID, leaderType);
end

-- ===========================================================================
--	The first free leader of the priority list, or any other free leader the host owns.
-- ===========================================================================
function FindFreeLeader( playerID, usedCivilizations )
	for _, leader in ipairs(MegaEarthSetup.AI) do
		if not usedCivilizations[GetCivilization(leader)] and IsOwned(playerID, leader) then
			return leader;
		end
	end
	for _, leader in ipairs(GetOwnedLeaders(playerID)) do
		if not usedCivilizations[GetCivilization(leader)] then
			return leader;
		end
	end
	return nil;
end

function GetOwnedLeaders( playerID )
	local owned = {};
	for leader in pairs(GetLeaders()) do
		if IsOwned(playerID, leader) then
			table.insert(owned, leader);
		end
	end
	table.sort(owned);
	return owned;
end

function ChooseLeaders( count )
	local chosen, used = {}, {};
	while #chosen < count do
		local leader = FindFreeLeader(0, used);
		if leader == nil then break; end
		used[GetCivilization(leader)] = true;
		table.insert(chosen, leader);
	end
	return chosen;
end

-- ===========================================================================
--	Writes the same values, in the same order, as the leader list in the lobby does.
-- ===========================================================================
function SetLeaderInLobby( playerID, leaderType )
	local leader = GetLeaders()[leaderType];
	local config = PlayerConfigurations[playerID];
	config:SetLeaderName(leader.Name);
	config:SetLeaderTypeName(leaderType);
	config:SetValue("CIVILIZATION_TYPE_NAME", leader.Civilization);
	config:SetValue("CIVILIZATION_TYPE_ID", DB.MakeHash(leader.Civilization));
	Network.BroadcastPlayerInfo(playerID);
end

-- ===========================================================================
function KeepLineup( ticket )
	if GameConfiguration.GetGameState() ~= GameStateTypes.GAMESTATE_PREGAME then
		return;		-- a saved game: everybody keeps the civilization they had
	end
	KeepOwnLeader();
	KeepTeam(ticket);
	if Network.IsGameHost() then
		KeepPlayerSlots(ticket.Humans or 1);
		KeepAILeaders();
	end
end

function GetSlots( slotStatus )
	local slots = {};
	for playerID = 0, MapConfiguration.GetMaxMajorPlayers() - 1 do
		local config = PlayerConfigurations[playerID];
		if config ~= nil and config:GetSlotStatus() == slotStatus then
			table.insert(slots, playerID);
		end
	end
	return slots;
end

-- The civilizations picked by the players, apart from the given one.
function GetPlayerCivilizations( exceptPlayerID )
	local civilizations = {};
	for _, playerID in ipairs(GetSlots(SlotStatus.SS_TAKEN)) do
		local civilization = GetCivilization(PlayerConfigurations[playerID]:GetLeaderTypeName());
		if playerID ~= exceptPlayerID and civilization ~= nil then
			civilizations[civilization] = true;
		end
	end
	return civilizations;
end

-- ===========================================================================
function KeepOwnLeader()
	local playerID = Network.GetLocalPlayerID();
	local config = PlayerConfigurations[playerID];
	if config == nil or config:GetSlotStatus() ~= SlotStatus.SS_TAKEN or GetCivilization(config:GetLeaderTypeName()) ~= nil then
		return;
	end
	local taken = GetPlayerCivilizations(playerID);
	local free = {};
	for _, leader in ipairs(GetOwnedLeaders(playerID)) do
		if not taken[GetCivilization(leader)] then
			table.insert(free, leader);
		end
	end
	if #free > 0 then
		local leader = free[(os.time() * 31 + playerID * 17) % #free + 1];
		Log("Your leader was random, now " .. leader);
		SetLeaderInLobby(playerID, leader);
	end
end

-- ===========================================================================
--	Puts both players in one team, once. Afterwards the team button in the lobby decides.
--	The host follows the ticket, the friend follows the host.
-- ===========================================================================
function KeepTeam( ticket )
	if m_teamChosen then return; end
	local playerID = Network.GetLocalPlayerID();
	local config = PlayerConfigurations[playerID];
	local team = ticket.SameTeam and TEAM_OF_THE_PLAYERS or TeamTypes.NO_TEAM;
	if not Network.IsGameHost() then
		local host = PlayerConfigurations[Network.GetGameHostPlayerID()];
		if host == nil then return; end
		team = host:GetTeam();
	end
	m_teamChosen = true;
	if config:GetTeam() ~= team then
		config:SetTeam(team);
		Network.BroadcastPlayerInfo(playerID);
		Log("Joined team " .. tostring(team));
	end
end

-- ===========================================================================
--	The game closes all empty slots when it opens a lobby. This opens the friend's slot again,
--	once. Afterwards the host may close it or give it to an AI player.
-- ===========================================================================
function KeepPlayerSlots( humans )
	for playerID = 0, humans - 1 do
		local config = PlayerConfigurations[playerID];
		if not m_slotsOpened and config:GetSlotStatus() == SlotStatus.SS_CLOSED then
			config:SetSlotStatus(SlotStatus.SS_OPEN);
			Network.BroadcastPlayerInfo(playerID);
		end
		local status = config:GetSlotStatus();
		local required = (status == SlotStatus.SS_OPEN);
		if status ~= SlotStatus.SS_TAKEN and config:IsHumanRequired() ~= required then
			config:SetValue("HUMAN_REQUIRED", required);
			Network.BroadcastPlayerInfo(playerID);
			Log("Slot " .. playerID .. (required and " waits for a player" or " no longer waits for a player")
				.. ", the game says " .. tostring(config:IsHumanRequired()));
		end
	end
	m_slotsOpened = true;
end

-- ===========================================================================
function KeepAILeaders()
	local slots = GetSlots(SlotStatus.SS_COMPUTER);
	local players = GetPlayerCivilizations();

	-- Which civilizations are in use, and which AI players have to change?
	local used, leaders, mustChange = {}, {}, {};
	for civilization in pairs(players) do used[civilization] = true; end
	for _, playerID in ipairs(slots) do
		local leader = PlayerConfigurations[playerID]:GetLeaderTypeName();
		local civilization = GetCivilization(leader);
		if civilization == nil or players[civilization] or leaders[leader] or not IsOwned(playerID, leader) then
			mustChange[playerID] = true;
		else
			used[civilization] = true;
			leaders[leader] = true;
		end
	end

	for _, playerID in ipairs(slots) do
		local config = PlayerConfigurations[playerID];
		local leader = config:GetLeaderTypeName();
		local moved = m_movedAside[playerID];
		if moved ~= nil and moved.To ~= leader then
			moved = nil;		-- somebody changed this AI by hand
		end
		if moved ~= nil and not used[GetCivilization(moved.From)] then
			ChangeAILeader(playerID, leader, moved.From, used);
			moved = nil;
		elseif mustChange[playerID] then
			local free = FindFreeLeader(playerID, used);
			if free ~= nil then
				ChangeAILeader(playerID, leader, free, used);
				if moved ~= nil then
					moved = { From = moved.From, To = free };
				elseif leader ~= nil and players[GetCivilization(leader)] and IsOwned(playerID, leader) then
					moved = { From = leader, To = free };
				end
			else
				Log("AI " .. playerID .. ": no leader left that you own, slot closed");
				config:SetSlotStatus(SlotStatus.SS_CLOSED);
				Network.BroadcastPlayerInfo(playerID);
			end
		end
		m_movedAside[playerID] = moved;
	end
end

function ChangeAILeader( playerID, before, after, usedCivilizations )
	Log("AI " .. playerID .. ": " .. tostring(before) .. " -> " .. after);
	usedCivilizations[GetCivilization(after)] = true;
	SetLeaderInLobby(playerID, after);
end

-- ===========================================================================
function LogOwnedLeaders()
	local owned = GetOwnedLeaders(Network.GetLocalPlayerID());
	local missing = {};
	local isOwned = {};
	for _, leader in ipairs(owned) do isOwned[leader] = true; end
	for leader in pairs(GetLeaders()) do
		if not isOwned[leader] then table.insert(missing, leader); end
	end
	table.sort(missing);
	Log("Owned leaders " .. #owned .. ": " .. table.concat(owned, " "));
	Log("Not owned " .. #missing .. ": " .. table.concat(missing, " "));
end
