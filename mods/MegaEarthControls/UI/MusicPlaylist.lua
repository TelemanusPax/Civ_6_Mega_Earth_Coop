-- ===========================================================================
--	Mega Earth Co-op: music playlist, the window
--	Opened from the Music button of the pause menu. Lists every civilization with the four versions of its
--	theme: tick what should play, play one now, repeat one, or let the ticked ones play in turn.
--	The playing itself is done by MusicPlayer.lua (ExposedMembers.MegaEarthMusic).
-- ===========================================================================
include("InstanceManager");

local m_civInstances = InstanceManager:new("CivInstance", "Root", Controls.ListStack);
local m_trackInstances = InstanceManager:new("TrackInstance", "Root", Controls.ListStack);
local m_rows = {};      -- { Kind = "civ"|"track", Instance, Group | Track }
local m_built = false;
local m_pauseWindow = nil;

local function Player() return ExposedMembers.MegaEarthMusic; end

local function Clock( seconds )
	seconds = math.max(0, math.floor(seconds));
	return string.format("%d:%02d", math.floor(seconds / 60), seconds % 60);
end

-- ===========================================================================
local function Refresh()
	local M = Player();
	if M == nil then return; end
	local on = 0;
	for _, row in ipairs(m_rows) do
		if row.Kind == "track" then
			local isOn = M.IsOn(row.Track);
			if isOn then on = on + 1; end
			row.Instance.Check:SetSelected(isOn);
			local playing = M.Active and M.Current == row.Track;
			row.Instance.Playing:SetHide(not playing);
		else
			local all = true;
			for _, track in ipairs(row.Group.Tracks) do
				if not M.IsOn(track) then all = false; break; end
			end
			row.Instance.Check:SetSelected(all);
		end
	end
	Controls.Count:SetText(Locale.Lookup("LOC_MEGAEARTH_MUSIC_COUNT", on, #M.Tracks));
	Controls.RepeatCheck:SetSelected(M.Repeat);
	Controls.ShuffleCheck:SetSelected(M.Shuffle);
	Controls.PlayButton:SetText(Locale.Lookup(M.Active and "LOC_MEGAEARTH_MUSIC_STOP" or "LOC_MEGAEARTH_MUSIC_PLAY"));
	Controls.PlayButton:SetToolTipString(Locale.Lookup(M.Active and "LOC_MEGAEARTH_MUSIC_STOP_TOOLTIP" or "LOC_MEGAEARTH_MUSIC_PLAY_TOOLTIP"));
	Controls.NextButton:SetDisabled(on == 0);
	Controls.PlayButton:SetDisabled((not M.Active) and on == 0);
end

local function RefreshClock()
	local M = Player();
	if M == nil then return; end
	if M.Active and M.Current then
		Controls.NowPlaying:SetText(Locale.Lookup("LOC_MEGAEARTH_MUSIC_NOW", M.Current.Name, M.Current.Version,
			Clock(M.Elapsed), Clock(M.Current.Length)));
	else
		Controls.NowPlaying:SetText(Locale.Lookup("LOC_MEGAEARTH_MUSIC_OFF"));
	end
end

local function Build()
	local M = Player();
	if m_built or M == nil then return; end
	m_built = true;
	for _, group in ipairs(M.Groups) do
		local civ = m_civInstances:GetInstance();
		civ.Check:SetText(group.Name);
		civ.Check:RegisterCallback(Mouse.eLClick, function()
			M.SetOn(group.Tracks, not civ.Check:IsSelected());
		end);
		table.insert(m_rows, { Kind = "civ", Instance = civ, Group = group });
		for _, track in ipairs(group.Tracks) do
			local row = m_trackInstances:GetInstance();
			-- Civilizations with two themes (Eleanor's England and France): name the leader on the line.
			local label = (track.Name ~= group.Name) and (track.Version .. " - " .. track.Name:sub(#group.Name + 2)) or track.Version;
			row.Check:SetText(label);
			row.Length:SetText(Clock(track.Length));
			row.Check:RegisterCallback(Mouse.eLClick, function() M.SetOn({ track }, not M.IsOn(track)); end);
			row.PlayNow:RegisterCallback(Mouse.eLClick, function()
				if not M.IsOn(track) then M.SetOn({ track }, true); end
				M.Play(track);
			end);
			table.insert(m_rows, { Kind = "track", Instance = row, Track = track });
		end
	end
	Controls.ListStack:CalculateSize();
	Controls.List:CalculateSize();
end

-- ===========================================================================
local function Open()
	Build();
	Refresh();
	RefreshClock();
	m_pauseWindow = ContextPtr:LookUpControl("/InGame/TopOptionsMenu/PauseWindow");
	if m_pauseWindow then m_pauseWindow:SetHide(true); end
	UIManager:QueuePopup(ContextPtr, PopupPriority.Current);
	UI.SetSoundStateValue("Game_Views", "Normal_View");  -- the pause menu turns the music down
	UI.PlaySound("UI_Screen_Open");
end

local function Close()
	UIManager:DequeuePopup(ContextPtr);
	if m_pauseWindow then
		m_pauseWindow:SetHide(false);
		UI.SetSoundStateValue("Game_Views", "Paused");
	end
	UI.PlaySound("UI_Screen_Close");
end

function OnInput( input )
	if input:GetMessageType() == KeyEvents.KeyUp and input:GetKey() == Keys.VK_ESCAPE then
		Close();
	end
	return true;
end

-- ===========================================================================
function Initialize()
	ContextPtr:SetInputHandler(OnInput, true);
	ContextPtr:SetUpdate(function() if not ContextPtr:IsHidden() then RefreshClock(); end end);
	LuaEvents.MegaEarthMusic_Open.Add(Open);
	LuaEvents.MegaEarthMusic_Changed.Add(function()
		if not ContextPtr:IsHidden() then Refresh(); RefreshClock(); end
	end);
	-- The pause menu can be closed under the window (Esc goes to the window first, but just in case).
	LuaEvents.InGameTopOptionsMenu_Close.Add(function()
		if not ContextPtr:IsHidden() then UIManager:DequeuePopup(ContextPtr); end
	end);
	Controls.CloseButton:RegisterCallback(Mouse.eLClick, Close);
	Controls.PlayButton:RegisterCallback(Mouse.eLClick, function()
		local M = Player();
		if M.Active then M.Stop(); else M.Start(); end
	end);
	Controls.NextButton:RegisterCallback(Mouse.eLClick, function() Player().Next(); end);
	Controls.RepeatCheck:RegisterCallback(Mouse.eLClick, function() Player().SetRepeat(not Player().Repeat); end);
	Controls.ShuffleCheck:RegisterCallback(Mouse.eLClick, function() Player().SetShuffle(not Player().Shuffle); end);
	Controls.AllOnButton:RegisterCallback(Mouse.eLClick, function() Player().SetOn(Player().Tracks, true); end);
	Controls.AllOffButton:RegisterCallback(Mouse.eLClick, function() Player().SetOn(Player().Tracks, false); end);
end
Initialize();
