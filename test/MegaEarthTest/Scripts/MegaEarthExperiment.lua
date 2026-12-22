-- Test only. AI experiments for the militia work, switched on by the scenario's "Test": { "Experiment": {...} }.
--
--   Starve = true   every second AI major (by player id) loses all strategic resources at the start of each
--                   of its turns, and is at war with the nearest AI major that keeps its resources
--   Log = true      prints "[EXP]" lines: each unit an AI major gets (built, bought or upgraded) and, every
--                   5 turns and at the end, the land army of every AI major by unit type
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
