-- ===========================================================================
--	Mega Earth Co-op: music playlist, the player
--
--	Every civilization has a theme in four versions (Ancient, Medieval, Industrial and Atomic). The game
--	plays one of them with two sound switches and the leader music event, as on the diplomacy screen:
--	  LEADER_SCREEN_CIVILIZATION  the civilization (UI.GetCivilizationSoundSwitchValueByLeader)
--	  Game_Location               the era version (UI.GetEraSoundSwitchValue)
--	While the playlist plays, the game's own music is paused (Pause_Game_Music) and resumed when the
--	player goes back to it (Resume_Game_Music). Game_Location is also read by the game's own music, so it
--	is set back to the player's era first.
--
--	Sound is local: each player has their own playlist and hears only that. The choices are kept with the
--	player's slot of the game (PlayerConfiguration), so they come back when the game is loaded again.
--	The window (MusicPlaylist.lua) reaches this file through ExposedMembers.MegaEarthMusic.
-- ===========================================================================
include("MusicLengths");

local DEFAULT_LENGTH = 240;  -- seconds, for themes whose length tools/build_music_list.py could not find
local SAVE_KEY = "MegaEarthMusic";
local VERSIONS = {
	{ Key = "Ancient",    Era = "ERA_ANCIENT",    Text = "LOC_MEGAEARTH_MUSIC_ANCIENT" },
	{ Key = "Medieval",   Era = "ERA_MEDIEVAL",   Text = "LOC_MEGAEARTH_MUSIC_MEDIEVAL" },
	{ Key = "Industrial", Era = "ERA_INDUSTRIAL", Text = "LOC_MEGAEARTH_MUSIC_INDUSTRIAL" },
	{ Key = "Modern",     Era = "ERA_MODERN",     Text = "LOC_MEGAEARTH_MUSIC_ATOMIC" },
};

local M = {
	Groups = {},    -- { Name, Tracks = { track... } } by civilization, sorted by name
	Tracks = {},    -- every track in list order; a track is { Id, Group, Name, Version, Switch, EraSwitch, Length }
	ById = {},
	Off = {},       -- ids of the tracks the player turned off
	Active = false, -- the playlist plays instead of the game's music
	Repeat = false, -- repeat the current track
	Shuffle = false,
	Current = nil,
	Elapsed = 0,
};
ExposedMembers.MegaEarthMusic = M;

local m_isGamePaused = false;
local m_inDiplomacy = false;
local m_restartIn = nil;   -- seconds until the current track is started again (after the diplomacy screen)

-- ===========================================================================
local function BuildTracks()
	local byCivilization = {};
	for row in GameInfo.CivilizationLeaders() do
		local civilization = GameInfo.Civilizations[row.CivilizationType];
		local leader = GameInfo.Leaders[row.LeaderType];
		if civilization and leader and civilization.StartingCivilizationLevelType == "CIVILIZATION_LEVEL_FULL_CIV" then
			local switch = UI.GetCivilizationSoundSwitchValueByLeader(leader.Index);
			if switch ~= nil and switch ~= -1 then
				local group = byCivilization[civilization.CivilizationType];
				if group == nil then
					group = { Name = Locale.Lookup(civilization.Name), Themes = {}, Tracks = {} };
					byCivilization[civilization.CivilizationType] = group;
				end
				if group.Themes[switch] == nil then
					group.Themes[switch] = Locale.Lookup(leader.Name):gsub("%s*%b()", "");  -- "Victoria (Age of Empire)" -> "Victoria"
					table.insert(group.Themes, switch);
				end
			end
		end
	end
	-- The civilizations of MegaEarthCivs borrow the theme of one of the game's. It is in the list once, under the game's name.
	local inGame = {};
	for civilizationType, group in pairs(byCivilization) do
		if not civilizationType:find("^CIVILIZATION_ME_") then
			for _, switch in ipairs(group.Themes) do inGame[switch] = true; end
		end
	end
	for civilizationType, group in pairs(byCivilization) do
		if civilizationType:find("^CIVILIZATION_ME_") and inGame[group.Themes[1]] then byCivilization[civilizationType] = nil; end
	end
	for _, group in pairs(byCivilization) do
		-- Leaders of the Leader Pass have a sound id of their own but no music of their own: they play their
		-- civilization's theme. Keep the ids that have their own music in the sound banks (MusicLengths), as
		-- Eleanor's England and France or Kublai's China and Mongolia; one id when none of them has.
		local own = {};
		for _, switch in ipairs(group.Themes) do
			if MegaEarthMusicLengths[switch] then table.insert(own, switch); own[switch] = group.Themes[switch]; end
		end
		if #own == 0 then
			own = { group.Themes[1] };
			own[group.Themes[1]] = group.Themes[group.Themes[1]];
		end
		group.Themes = own;
		table.insert(M.Groups, group);
	end
	table.sort(M.Groups, function(a, b) return Locale.Compare(a.Name, b.Name) == -1; end);
	for _, group in ipairs(M.Groups) do
		for _, switch in ipairs(group.Themes) do
			local lengths = MegaEarthMusicLengths[switch] or {};
			-- Two leaders of one civilization with their own theme (Eleanor's England and France): name the leader.
			local name = (#group.Themes > 1) and (group.Name .. " (" .. group.Themes[switch] .. ")") or group.Name;
			for _, version in ipairs(VERSIONS) do
				local era = GameInfo.Eras[version.Era];
				local track = {
					Id = tostring(switch) .. ":" .. version.Key,
					Group = group,
					Name = name,
					Version = Locale.Lookup(version.Text),
					Switch = switch,
					EraSwitch = era and UI.GetEraSoundSwitchValue(era.Hash) or -1,
					Length = lengths[version.Key] or DEFAULT_LENGTH,
				};
				table.insert(group.Tracks, track);
				table.insert(M.Tracks, track);
				M.ById[track.Id] = track;
			end
		end
	end
end

-- ===========================================================================
--	Saving: "1|repeat|shuffle|off id,off id,..." in the local player's slot
-- ===========================================================================
function M.Save()
	local player = Game.GetLocalPlayer();
	if player == -1 or PlayerConfigurations[player] == nil then return; end
	local off = {};
	for id in pairs(M.Off) do table.insert(off, id); end
	PlayerConfigurations[player]:SetValue(SAVE_KEY, table.concat({ M.Active and "1" or "0", M.Repeat and "1" or "0",
		M.Shuffle and "1" or "0", table.concat(off, ",") }, "|"));
end

local function Load()
	local player = Game.GetLocalPlayer();
	local text = (player ~= -1 and PlayerConfigurations[player]) and PlayerConfigurations[player]:GetValue(SAVE_KEY);
	if type(text) ~= "string" then return false; end
	local parts = {};
	for part in (text .. "|"):gmatch("([^|]*)|") do table.insert(parts, part); end
	M.Repeat = parts[2] == "1";
	M.Shuffle = parts[3] == "1";
	for id in (parts[4] or ""):gmatch("[^,]+") do
		if M.ById[id] then M.Off[id] = true; end
	end
	return parts[1] == "1";
end

-- ===========================================================================
--	Playing
-- ===========================================================================
local function Changed()
	LuaEvents.MegaEarthMusic_Changed();
end

function M.IsOn( track )
	return not M.Off[track.Id];
end

function M.Play( track )
	if not m_isGamePaused then
		UI.PlaySound("Pause_Game_Music");
		m_isGamePaused = true;
	end
	UI.PlaySound("Stop_Leader_Music");
	UI.SetSoundSwitchValue("LEADER_SCREEN_CIVILIZATION", track.Switch);
	UI.SetSoundSwitchValue("Game_Location", track.EraSwitch);
	UI.PlaySound("Play_Leader_Music");
	M.Active = true;
	M.Current = track;
	M.Elapsed = 0;
	m_restartIn = nil;
	M.Save();
	Changed();
end

-- The next track that is on, after the current one (or a random one); nil when all are off.
local function NextTrack()
	local on = {};
	for _, track in ipairs(M.Tracks) do
		if M.IsOn(track) then table.insert(on, track); end
	end
	if #on == 0 then return nil; end
	if M.Shuffle and #on > 1 then
		local pick;
		repeat pick = on[math.random(#on)]; until pick ~= M.Current;
		return pick;
	end
	local start = 0;
	if M.Current then
		for i, track in ipairs(M.Tracks) do
			if track == M.Current then start = i; break; end
		end
	end
	for step = 1, #M.Tracks do
		local track = M.Tracks[(start + step - 1) % #M.Tracks + 1];
		if M.IsOn(track) then return track; end
	end
	return on[1];
end

function M.Next()
	local track = NextTrack();
	if track then M.Play(track); else M.Stop(); end
end

function M.Start()
	if M.Current and M.IsOn(M.Current) then M.Play(M.Current); else M.Next(); end
end

-- Back to the game's own music.
function M.Stop()
	UI.PlaySound("Stop_Leader_Music");
	local player = Game.GetLocalPlayer();
	if player ~= -1 then
		UI.SetSoundSwitchValue("Game_Location", UI.GetNormalEraSoundSwitchValue(player));
	end
	if m_isGamePaused then
		UI.PlaySound("Resume_Game_Music");
		m_isGamePaused = false;
	end
	M.Active = false;
	M.Elapsed = 0;
	m_restartIn = nil;
	M.Save();
	Changed();
end

function M.SetOn( tracks, isOn )
	for _, track in ipairs(tracks) do
		M.Off[track.Id] = (not isOn) or nil;
	end
	M.Save();
	Changed();
end

function M.SetRepeat( value ) M.Repeat = value; M.Save(); Changed(); end
function M.SetShuffle( value ) M.Shuffle = value; M.Save(); Changed(); end

-- ===========================================================================
-- The diplomacy screen plays the other leader's theme and stops it when it closes; the playlist waits
-- and starts its track again after. Read from the screen itself: its open and close events need not pair up.
local function InDiplomacy()
	local view = ContextPtr:LookUpControl("/InGame/DiplomacyActionView");
	return view ~= nil and not view:IsHidden();
end

function OnUpdate( deltaTime )
	M.Ticks = (M.Ticks or 0) + 1;
	if not M.Active then return; end
	if InDiplomacy() then
		m_inDiplomacy = true;
		return;
	end
	if m_inDiplomacy then
		m_inDiplomacy = false;
		m_restartIn = 0.5;  -- after the diplomacy screen has stopped its music
	end
	if m_restartIn then
		m_restartIn = m_restartIn - deltaTime;
		if m_restartIn <= 0 then
			m_isGamePaused = false;  -- the diplomacy screen may have resumed it
			M.Play(M.Current);
		end
		return;
	end
	M.Elapsed = M.Elapsed + deltaTime;
	if M.Current and M.Elapsed >= M.Current.Length + 1 then
		if M.Repeat then M.Play(M.Current); else M.Next(); end
	end
end

-- Some moments (a new era, a loaded game) can start the game's music again.
function OnTurnBegin()
	if M.Active and m_isGamePaused then
		UI.PlaySound("Pause_Game_Music");
	end
end

-- ===========================================================================
--	The Music button of the pause menu, right after Options
-- ===========================================================================
local PAUSE_MENU = "/InGame/TopOptionsMenu/";

function AddPauseMenuButton()
	local stack = ContextPtr:LookUpControl(PAUSE_MENU .. "MainStack");
	local options = ContextPtr:LookUpControl(PAUSE_MENU .. "OptionsButton");
	if stack == nil or options == nil then
		print("[MegaEarth] Pause menu not found, no Music button");
		return;
	end
	Controls.MusicButton:ChangeParent(stack);
	for i, child in ipairs(stack:GetChildren()) do
		if child == options or child:GetID() == "OptionsButton" then
			stack:AddChildAtIndex(Controls.MusicButton, i);
			break;
		end
	end
	stack:CalculateSize();
	Controls.MusicButton:RegisterCallback(Mouse.eLClick, function() LuaEvents.MegaEarthMusic_Open(); end);
	Controls.MusicButton:RegisterCallback(Mouse.eMouseEnter, function() UI.PlaySound("Main_Menu_Mouse_Over"); end);
end

-- ===========================================================================
function Initialize()
	BuildTracks();
	local wasActive = Load();
	ContextPtr:SetUpdate(OnUpdate);
	ContextPtr:SetHide(false);  -- an added context starts hidden, and a hidden one gets no updates (no clock)
	Events.TurnBegin.Add(OnTurnBegin);
	Events.LoadGameViewStateDone.Add(function()
		AddPauseMenuButton();
		if wasActive then M.Start(); end
	end);
	print("[MegaEarth] Music playlist: " .. #M.Groups .. " civilizations, " .. #M.Tracks .. " themes");
end
Initialize();
