-- Test only. AI experiments for the militia work, switched on by the scenario's "Test": { "Experiment": {...} }.
--
--   Starve = true   every second AI major (by player id) loses all strategic resources at the start of each
--                   of its turns, and is at war with the nearest AI major that keeps its resources
--   Log = true      prints "[EXP]" lines: each unit an AI major gets (built, bought or upgraded) and, every
--                   5 turns and at the end, the land army of every AI major by unit type
--   Fights = true   prints "[EXP] fight" lines: every combat between two land units, with both unit types, the
--                   damage each had before and after (100 = dead), and the defender's tile (hills, woods, river,
--                   fortified); tools/exp_report.py sums them up
include("MegaEarthTestConfig");

local CONFIG = (MegaEarthTestConfig or {}).Experiment;
if CONFIG == nil then return; end

local function Out( message ) print("[EXP] " .. message); end

local m_starved = {};		-- player id -> true
local m_enemy = {};		-- starved player id -> rich enemy id
local m_strategic = {};

for row in GameInfo.Resources() do
	if row.ResourceClassType == "RESOURCECLASS_STRATEGIC" then table.insert(m_strategic, row.Index); end
end

local function Capital( id )
	local capital = Players[id]:GetCities():GetCapitalCity();
	return capital;
end

local function Majors()
	local ids = {};
	for _, id in ipairs(PlayerManager.GetAliveMajorIDs()) do
		if not Players[id]:IsHuman() then table.insert(ids, id); end
	end
	table.sort(ids);
	return ids;
end

-- Pairs every AI major with its nearest unpaired neighbour (by capital distance, closest pairs first);
-- in each pair one side is starved of strategic resources and the other declares war on it.
-- Waits until every AI major has a capital (a game started in a later era begins with settlers).
local function Setup()
	local ids = Majors();
	for _, id in ipairs(ids) do
		if Capital(id) == nil then return false; end
	end
	local pairs_ = {};
	for i = 1, #ids do
		for j = i + 1, #ids do
			local a, b = Capital(ids[i]), Capital(ids[j]);
			table.insert(pairs_, { ids[i], ids[j], Map.GetPlotDistance(a:GetX(), a:GetY(), b:GetX(), b:GetY()) });
		end
	end
	table.sort(pairs_, function(x, y) return x[3] < y[3]; end);
	local used, flip = {}, false;
	for _, pair in ipairs(pairs_) do
		local a, b, d = pair[1], pair[2], pair[3];
		if not used[a] and not used[b] then
			used[a], used[b] = true, true;
			flip = not flip;
			local poor, rich = a, b;
			if flip then poor, rich = b, a; end
			if CONFIG.Starve then m_starved[poor] = true; end
			m_enemy[poor] = rich;
			if CONFIG.War ~= false then
				local ok, message = pcall(function() Players[rich]:GetDiplomacy():DeclareWarOn(poor, WarTypes.FORMAL_WAR, true); end);
				if not ok then ok, message = pcall(function() Players[rich]:GetDiplomacy():DeclareWarOn(poor); end); end
				Out("war " .. rich .. " -> " .. poor .. " distance " .. d .. " at war "
					.. tostring(Players[rich]:GetDiplomacy():IsAtWarWith(poor)) .. (ok and "" or (" error " .. tostring(message))));
			end
		end
	end
	local list = {};
	for id in pairs(m_starved) do table.insert(list, id); end
	table.sort(list);
	Out("starved " .. table.concat(list, " "));
	return true;
end

local function Starve( id )
	if not m_starved[id] then return; end
	local resources = Players[id]:GetResources();
	for _, index in ipairs(m_strategic) do
		local amount = resources:GetResourceAmount(index);
		if amount > 0 then resources:ChangeResourceAmount(index, -amount); end
	end
end

local function Army( id )
	local counts, names = {}, {};
	for _, unit in Players[id]:GetUnits():Members() do
		local row = GameInfo.Units[unit:GetType()];
		if row.FormationClass == "FORMATION_CLASS_LAND_COMBAT" then
			local name = row.UnitType:gsub("^UNIT_", "");
			if counts[name] == nil then table.insert(names, name); counts[name] = 0; end
			counts[name] = counts[name] + 1;
		end
	end
	table.sort(names);
	local parts = {};
	for _, name in ipairs(names) do table.insert(parts, name .. "=" .. counts[name]); end
	return table.concat(parts, " ");
end

local function Report()
	for _, id in ipairs(Majors()) do
		Out("army turn " .. Game.GetCurrentGameTurn() .. " p" .. id .. (m_starved[id] and " starved" or " rich")
			.. " cities " .. Players[id]:GetCities():GetCount() .. ": " .. Army(id));
	end
end

-- Damage before a fight: the game reports a fight only after it, so the damage of every unit is noted at the
-- start of each player's turn and after each fight.
local m_damage = {};
local function Key( player, id ) return player * 1000000 + id; end
local function NoteDamage()
	for _, id in ipairs(PlayerManager.GetAliveIDs()) do
		for _, unit in Players[id]:GetUnits():Members() do m_damage[Key(id, unit:GetID())] = unit:GetDamage(); end
	end
end

local function LandUnit( player, id )
	if player == nil or player < 0 or id == nil or id < 0 then return nil; end
	local unit = Players[player]:GetUnits():FindID(id);
	if unit == nil then return nil; end
	local row = GameInfo.Units[unit:GetType()];
	if row.FormationClass ~= "FORMATION_CLASS_LAND_COMBAT" then return nil; end
	return unit, row;
end

local function Side( player )
	if m_starved[player] then return "starved"; end
	if Players[player]:IsHuman() then return "human"; end
	if Players[player]:IsMajor() then return "rich"; end
	return "minor";
end

local function OnFight( attackerPlayer, attackerId, defenderPlayer, defenderId )
	local attacker, attackerRow = LandUnit(attackerPlayer, attackerId);
	local defender, defenderRow = LandUnit(defenderPlayer, defenderId);
	if attacker == nil or defender == nil then return; end
	local function After( unit ) return (unit:IsDead() or unit:IsDelayedDeath()) and 100 or unit:GetDamage(); end
	local a0 = m_damage[Key(attackerPlayer, attackerId)] or 0;
	local d0 = m_damage[Key(defenderPlayer, defenderId)] or 0;
	local a1, d1 = After(attacker), After(defender);
	m_damage[Key(attackerPlayer, attackerId)] = a1;
	m_damage[Key(defenderPlayer, defenderId)] = d1;
	-- A unit that died has left the map, so its tile is unknown then.
	local plot = Map.GetPlot(defender:GetX(), defender:GetY());
	local tile = {};
	if plot == nil then
		table.insert(tile, "unknown");
	else
		if plot:IsHills() then table.insert(tile, "hills"); end
		if plot:GetFeatureType() ~= -1 then table.insert(tile, (GameInfo.Features[plot:GetFeatureType()].FeatureType:gsub("^FEATURE_", ""))); end
		if plot:IsRiver() then table.insert(tile, "river"); end
		if plot:IsCity() then table.insert(tile, "city"); end
		if defender:GetFortifyTurns() > 0 then table.insert(tile, "fortified"); end
	end
	-- A ranged attack: the attacker can shoot and took no damage.
	local ranged = (attackerRow.RangedCombat or 0) > 0 and a1 == a0;
	Out(string.format("fight turn %d %s p%d %s %d>%d vs %s p%d %s %d>%d %s %s", Game.GetCurrentGameTurn(),
		Side(attackerPlayer), attackerPlayer, attackerRow.UnitType, a0, a1,
		Side(defenderPlayer), defenderPlayer, defenderRow.UnitType, d0, d1, ranged and "ranged" or "melee",
		#tile > 0 and table.concat(tile, ",") or "open"));
end

if CONFIG.Fights then
	GameEvents.OnCombatOccurred.Add(function( ... )
		local ok, message = pcall(OnFight, ...);
		if not ok then Out("fight log error " .. tostring(message)); end
	end);
	GameEvents.PlayerTurnStarted.Add(function() NoteDamage(); end);
end

local m_ready = false;
GameEvents.PlayerTurnStarted.Add(function( id )
	if not m_ready and Setup() then
		m_ready = true;
		Report();
	end
	Starve(id);
end);

GameEvents.OnGameTurnStarted.Add(function( turn )
	if m_ready and turn % 5 == 0 then Report(); end
end);

Out("experiment script loaded: starve " .. tostring(CONFIG.Starve));
