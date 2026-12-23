-- ===========================================================================
--	Mega Earth Co-op: who plays whom
--
--	Every game has the civilizations of the line-up in MegaEarthSetup.lua: the players play two of
--	them, AI players all the others. To play another one, a player picks "Swap" on its row in the
--	lobby. The game then moves the player into that slot and the AI player into the player's old
--	one, and every slot keeps its civilization. Picking a leader from the list works as well: the
--	AI player who had that leader takes over the player's old one.
--
--	While the lobby is open, KeepLineup looks at all slots twice a second:
--	  - every leader of the line-up is in the game once. A leader that nobody has goes to an AI
--	    player whose leader is not needed, or to an AI player in a new slot when a player picked a
--	    civilization from outside the line-up. AI players that are not needed leave again.
--	  - an AI player that the host removes (the slot set to "Closed") stays out. If the host opens
--	    a slot for an AI player again, the first civilization that is not in the game comes back.
--	  - no civilization is in the game twice. If a player picks another leader of a civilization
--	    of the line-up (Victoria for England), the AI player of that civilization leaves. If both
--	    players pick the same civilization, the host keeps it and the friend gets another one.
--	  - a leader the host does not own is replaced by another leader of the same civilization,
--	    or by the first free one of MegaEarthSetup.Substitutes
--	  - after a swap, team and difficulty go with the player and with the AI player. The game
--	    leaves them with the slot, which would put the AI player in the players' team.
--	  - a player who is still "Random", or swapped into a civilization they do not own, gets a
--	    leader of the line-up that they own
--	  - an empty player slot blocks the start, so the host cannot start alone by accident
-- ===========================================================================
local PLAYER_DOMAIN = "Players:Expansion2_Players";
local MAP_FILE = "{ccdef404-cd68-48a8-bfd2-8a677593149b}Maps/MegaEarthXL.Civ6Map";
local TEAM_OF_THE_PLAYERS = 0;

local m_leaders = nil;			-- leader type -> { Civilization, Name }
local m_before = nil;			-- the slots on the last look, see ReadSlots
local m_localBefore = nil;		-- this player's slot on the last look
local m_removed = {};			-- leaders of AI players that the host removed
local m_reserved = {};			-- leaders kept free for players who have none yet
local m_lineupLogged = false;
local m_noSlotLogged = {};		-- leaders for whom all slots were full
local m_teamChosen = false;
local m_slotsOpened = false;

-- ===========================================================================
function GetLeaders()
	if m_leaders == nil then
		m_leaders = {};
		-- Only leaders with a start position on the map: that leaves out Eleanor as leader of France.
		local rows = DB.ConfigurationQuery("SELECT LeaderType, LeaderName, CivilizationType FROM Players WHERE Domain = ?"
			.. " AND LeaderType IN (SELECT LeaderType FROM MapLeaders WHERE Map = ?)", PLAYER_DOMAIN, MAP_FILE);
		for _, row in ipairs(rows or {}) do
			m_leaders[row.LeaderType] = { Civilization = row.CivilizationType, Name = row.LeaderName };
		end
	end
	return m_leaders;
end

function GetCivilization( leaderType )
	local leader = leaderType and GetLeaders()[leaderType];
	return leader and leader.Civilization;
end

-- The game only knows which leaders are owned once the lobby is open. Before that it says yes to all.
function IsOwned( playerID, leaderType )
	return GetCivilization(leaderType) ~= nil and Modding.IsLeaderAllowed(playerID, leaderType);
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

-- ===========================================================================
--	The line-up as this player can have it. A leader they do not own is replaced by another
--	leader of the same civilization, or else by the first substitute with a new civilization.
-- ===========================================================================
function GetLineup( playerID )
	local chosen, used, civilizations = {}, {}, {};
	local function Choose( index, leader )
		chosen[index] = leader;
		used[leader] = true;
		civilizations[GetCivilization(leader)] = true;
	end
	for index, leader in ipairs(MegaEarthSetup.Lineup) do
		if IsOwned(playerID, leader) then
			Choose(index, leader);
		end
	end
	if #MegaEarthSetup.Lineup > CountKeys(chosen) then
		local owned = GetOwnedLeaders(playerID);
		for index, leader in ipairs(MegaEarthSetup.Lineup) do
			for _, other in ipairs(owned) do
				if chosen[index] == nil and not used[other] and GetCivilization(other) == GetCivilization(leader) then
					Choose(index, other);
				end
			end
		end
		for index in ipairs(MegaEarthSetup.Lineup) do
			for _, other in ipairs(MegaEarthSetup.Substitutes) do
				if chosen[index] == nil and not used[other] and IsOwned(playerID, other) and not civilizations[GetCivilization(other)] then
					Choose(index, other);
				end
			end
		end
	end
	local lineup = {};
	for index in ipairs(MegaEarthSetup.Lineup) do
		if chosen[index] ~= nil then
			table.insert(lineup, chosen[index]);
		end
	end
	return lineup;
end

function CountKeys( items )
	local count = 0;
	for _ in pairs(items) do count = count + 1; end
	return count;
end

function LogLineup( lineup )
	if m_lineupLogged then return; end
	m_lineupLogged = true;
	local inLineup = {};
	for _, leader in ipairs(lineup) do inLineup[leader] = true; end
	local replaced = {};
	for _, leader in ipairs(MegaEarthSetup.Lineup) do
		if not inLineup[leader] then table.insert(replaced, leader); end
	end
	Log("Line-up of " .. #lineup .. " leaders" .. (#replaced > 0 and (", the host does not own " .. table.concat(replaced, " ")) or ""));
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

function SetTeamAndDifficulty( playerID, team, handicap )
	local config = PlayerConfigurations[playerID];
	if config:GetTeam() == team and (handicap == nil or config:GetHandicapTypeID() == handicap) then
		return false;
	end
	config:SetTeam(team);
	if handicap ~= nil then
		config:SetValue("HANDICAP_TYPE_ID", handicap);
	end
	Network.BroadcastPlayerInfo(playerID);
	return true;
end

-- ===========================================================================
function KeepLineup( ticket )
	if GameConfiguration.GetGameState() ~= GameStateTypes.GAMESTATE_PREGAME then
		return;		-- a saved game: everybody keeps the civilization they had
	end
	KeepOwnSwap();
	KeepOwnLeader();
	KeepTeam(ticket);
	if Network.IsGameHost() then
		KeepAISwaps(ticket);
		KeepRemoved();
		KeepPlayerSlots(ticket.Humans or 1);
		KeepAILeaders(ticket);
	end
	m_before = ReadSlots();
	m_localBefore = Network.GetLocalPlayerID();
end

-- The slots of major civilizations, in order.
function GetSlotIDs()
	local slots = {};
	for playerID = 0, MapConfiguration.GetMaxMajorPlayers() - 1 do
		if PlayerConfigurations[playerID] ~= nil then
			table.insert(slots, playerID);
		end
	end
	return slots;
end

function ReadSlots()
	local slots = {};
	for _, playerID in ipairs(GetSlotIDs()) do
		local config = PlayerConfigurations[playerID];
		slots[playerID] = { Status = config:GetSlotStatus(), Leader = config:GetLeaderTypeName(),
			Team = config:GetTeam(), Handicap = config:GetHandicapTypeID() };
	end
	return slots;
end

function GetSlots( slotStatus )
	local slots = {};
	for _, playerID in ipairs(GetSlotIDs()) do
		if PlayerConfigurations[playerID]:GetSlotStatus() == slotStatus then
			table.insert(slots, playerID);
		end
	end
	return slots;
end

function IsPlayerSlot( status )
	return status == SlotStatus.SS_TAKEN or status == SlotStatus.SS_OPEN;
end

-- ===========================================================================
--	After a swap this player is in another slot, which still has its own team and difficulty.
--	The player takes theirs along.
-- ===========================================================================
function KeepOwnSwap()
	local playerID = Network.GetLocalPlayerID();
	local before = m_before ~= nil and m_localBefore ~= nil and m_localBefore ~= playerID and m_before[m_localBefore];
	if not before then return; end
	Log("Swapped from slot " .. m_localBefore .. " to slot " .. playerID .. ": " .. tostring(before.Leader) .. " -> "
		.. tostring(PlayerConfigurations[playerID]:GetLeaderTypeName()));
	if SetTeamAndDifficulty(playerID, before.Team, before.Handicap) then
		Log("Kept team " .. tostring(before.Team));
	end
end

-- ===========================================================================
--	A player who is "Random", or swapped into a civilization they do not own, gets a leader:
--	  - after such a swap, the one they had
--	  - after picking "Random" in the list, any of the line-up that an AI player has
--	  - on joining, the leader of the line-up that nobody has: the one kept free for them
-- ===========================================================================
function KeepOwnLeader()
	local playerID = Network.GetLocalPlayerID();
	local config = PlayerConfigurations[playerID];
	if config == nil or config:GetSlotStatus() ~= SlotStatus.SS_TAKEN then
		return;
	end
	local leader = config:GetLeaderTypeName();
	local reason = "Your leader was random";
	if IsOwned(playerID, leader) then
		if not IsHostCivilization(leader) then
			return;
		end
		reason = "The host has the civilization of " .. leader;
	elseif GetCivilization(leader) ~= nil then
		reason = "You do not own " .. leader;
	end
	local chosen = ChooseOwnLeader(playerID, leader);
	if chosen ~= nil then
		Log(reason .. ", now " .. chosen);
		SetLeaderInLobby(playerID, chosen);
	end
end

-- True if the host, as another player, already plays this leader's civilization.
function IsHostCivilization( leader )
	local host = PlayerConfigurations[Network.GetGameHostPlayerID()];
	return not Network.IsGameHost() and host ~= nil and host:GetSlotStatus() == SlotStatus.SS_TAKEN
		and GetCivilization(leader) ~= nil and GetCivilization(host:GetLeaderTypeName()) == GetCivilization(leader);
end

function ChooseOwnLeader( playerID, leader )
	local function CanPlay( other ) return IsOwned(playerID, other) and not IsHostCivilization(other); end
	local holders = {};		-- leader -> slot status of the other players that have it
	for otherID, slot in pairs(ReadSlots()) do
		if otherID ~= playerID and (slot.Status == SlotStatus.SS_TAKEN or slot.Status == SlotStatus.SS_COMPUTER) and slot.Leader ~= nil then
			holders[slot.Leader] = holders[slot.Leader] or slot.Status;
		end
	end
	local before = m_before ~= nil and m_localBefore ~= nil and m_before[m_localBefore];
	if before and GetCivilization(before.Leader) ~= nil then
		if GetCivilization(leader) ~= nil then
			-- swapped into a civilization this player does not own: back to the one they had
			if CanPlay(before.Leader) and holders[before.Leader] ~= SlotStatus.SS_TAKEN then
				return before.Leader;
			end
		else
			-- "Random" picked in the list: any of the line-up that an AI player has
			local choices = {};
			for _, other in ipairs(MegaEarthSetup.Lineup) do
				if holders[other] == SlotStatus.SS_COMPUTER and CanPlay(other) then
					table.insert(choices, other);
				end
			end
			if #choices > 0 then
				return choices[(os.time() * 31 + playerID * 17) % #choices + 1];
			end
		end
	end
	for _, wanted in ipairs({ "nobody", SlotStatus.SS_COMPUTER }) do
		for _, other in ipairs(MegaEarthSetup.Lineup) do
			if (holders[other] or "nobody") == wanted and CanPlay(other) then
				return other;
			end
		end
	end
	for _, other in ipairs(GetOwnedLeaders(playerID)) do
		if holders[other] == nil and CanPlay(other) then
			return other;
		end
	end
	return nil;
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
--	After a swap the AI player is in the player's old slot, with the player's team and
--	difficulty. It gets back the ones it had. A slot that becomes an AI player otherwise, by hand,
--	gets the AI players' difficulty and no team.
-- ===========================================================================
function KeepAISwaps( ticket )
	if m_before == nil then return; end
	local toAI, toPlayer = {}, {};
	for playerID, slot in pairs(ReadSlots()) do
		local before = m_before[playerID];
		if before ~= nil and slot.Status == SlotStatus.SS_COMPUTER and IsPlayerSlot(before.Status) then
			table.insert(toAI, playerID);
		elseif before ~= nil and before.Status == SlotStatus.SS_COMPUTER and IsPlayerSlot(slot.Status) then
			table.insert(toPlayer, playerID);
		end
	end
	table.sort(toAI);
	table.sort(toPlayer);
	for index, playerID in ipairs(toAI) do
		local from = toPlayer[index] ~= nil and m_before[toPlayer[index]];
		local team = from and from.Team or TeamTypes.NO_TEAM;
		local handicap = from and from.Handicap or (ticket.AIDifficulty and DB.MakeHash(ticket.AIDifficulty));
		if SetTeamAndDifficulty(playerID, team, handicap) then
			Log("AI " .. playerID .. ": team " .. tostring(team) .. (from and (", as in slot " .. toPlayer[index]) or ""));
		end
	end
end

-- ===========================================================================
--	An AI player that was there on the last look and is gone now: the host removed it.
-- ===========================================================================
function KeepRemoved()
	if m_before == nil then return; end
	for playerID, slot in pairs(ReadSlots()) do
		local before = m_before[playerID];
		if before ~= nil and before.Status == SlotStatus.SS_COMPUTER and slot.Status == SlotStatus.SS_CLOSED
			and GetCivilization(before.Leader) ~= nil then
			m_removed[before.Leader] = true;
			Log("Removed by the host: " .. before.Leader);
		end
	end
end

-- ===========================================================================
--	The game closes all empty slots when it opens a lobby. This opens the friend's slot again,
--	once. Every empty slot waits for a player, so the game cannot start without them.
-- ===========================================================================
function KeepPlayerSlots( humans )
	if not m_slotsOpened then
		m_slotsOpened = true;
		for playerID = 1, humans - 1 do
			local config = PlayerConfigurations[playerID];
			if config:GetSlotStatus() == SlotStatus.SS_CLOSED then
				config:SetSlotStatus(SlotStatus.SS_OPEN);
				Network.BroadcastPlayerInfo(playerID);
			end
		end
	end
	for _, playerID in ipairs(GetSlotIDs()) do
		local config = PlayerConfigurations[playerID];
		local status = config:GetSlotStatus();
		local required = (status == SlotStatus.SS_OPEN);
		if status ~= SlotStatus.SS_TAKEN and config:IsHumanRequired() ~= required then
			config:SetValue("HUMAN_REQUIRED", required);
			Network.BroadcastPlayerInfo(playerID);
			Log("Slot " .. playerID .. (required and " waits for a player" or " no longer waits for a player")
				.. ", the game says " .. tostring(config:IsHumanRequired()));
		end
	end
end

-- ===========================================================================
--	Every civilization of the line-up is in the game once, with a player or with an AI player.
-- ===========================================================================
function KeepAILeaders( ticket )
	local lineup = GetLineup(Network.GetLocalPlayerID());
	LogLineup(lineup);
	local wanted = {};
	for _, leader in ipairs(lineup) do wanted[leader] = true; end

	-- The players' civilizations, and how many players still need one: "Random" or an empty slot.
	local players, waiting, ais = {}, 0, {};
	for _, playerID in ipairs(GetSlotIDs()) do
		local config = PlayerConfigurations[playerID];
		local status = config:GetSlotStatus();
		local leader = config:GetLeaderTypeName();
		if status == SlotStatus.SS_TAKEN and GetCivilization(leader) ~= nil then
			players[GetCivilization(leader)] = true;
		elseif IsPlayerSlot(status) then
			waiting = waiting + 1;
		elseif status == SlotStatus.SS_COMPUTER then
			table.insert(ais, playerID);
		end
	end

	-- AI players with a leader of the line-up keep it. The others are free.
	local held, free = {}, {};
	for _, playerID in ipairs(ais) do
		local leader = PlayerConfigurations[playerID]:GetLeaderTypeName();
		if wanted[leader] and not players[GetCivilization(leader)] and not held[leader] then
			held[leader] = true;
		else
			table.insert(free, playerID);
		end
	end

	-- Leaders that nobody has. Some stay free for the players who need one, the same as before.
	local missing, reserved, count = {}, {}, 0;
	for _, leader in ipairs(lineup) do
		if not players[GetCivilization(leader)] and not held[leader] then
			table.insert(missing, leader);
		end
	end
	for _, earlier in ipairs({ true, false }) do
		for _, leader in ipairs(missing) do
			if count < waiting and not reserved[leader] and (m_reserved[leader] or not earlier) then
				reserved[leader] = true;
				count = count + 1;
			end
		end
	end
	m_reserved = reserved;

	-- First those that must be there, then the removed ones if the host opened more slots for AI players.
	local order = {};
	for _, removed in ipairs({ false, true }) do
		for _, leader in ipairs(missing) do
			if not reserved[leader] and (m_removed[leader] or false) == removed then
				table.insert(order, leader);
			end
		end
	end
	for _, leader in ipairs(order) do
		if not m_removed[leader] or #free > 0 then
			m_removed[leader] = nil;
			local playerID = table.remove(free, 1) or OpenSlot(ticket);
			if playerID == nil then
				if not m_noSlotLogged[leader] then
					m_noSlotLogged[leader] = true;
					Log("AI: no slot left for " .. leader);
				end
				break;
			end
			Log("AI " .. playerID .. ": " .. tostring(PlayerConfigurations[playerID]:GetLeaderTypeName()) .. " -> " .. leader);
			SetLeaderInLobby(playerID, leader);
		end
	end
	for _, playerID in ipairs(free) do
		local config = PlayerConfigurations[playerID];
		Log("AI " .. playerID .. ": " .. tostring(config:GetLeaderTypeName()) .. " is not needed, slot closed");
		config:SetSlotStatus(SlotStatus.SS_CLOSED);
		Network.BroadcastPlayerInfo(playerID);
	end
end

-- A new AI player in the first closed slot.
function OpenSlot( ticket )
	for _, playerID in ipairs(GetSlots(SlotStatus.SS_CLOSED)) do
		local config = PlayerConfigurations[playerID];
		config:SetSlotStatus(SlotStatus.SS_COMPUTER);
		config:SetTeam(TeamTypes.NO_TEAM);
		if ticket.AIDifficulty ~= nil then
			config:SetValue("HANDICAP_TYPE_ID", DB.MakeHash(ticket.AIDifficulty));
		end
		return playerID;
	end
	return nil;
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
